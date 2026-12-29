from __future__ import annotations

from copy import deepcopy

import torch
from depth_anything_3.utils.geometry import affine_inverse
from pi3.models.pi3 import Pi3
from safetensors.torch import load_file

from ...geometry.focal import recover_focal_shift
from ..nvs.depth_heads import Pi3DepthHead
from .base import BackboneOutput, DepthBackbone


def _intrinsics_from_focal_center(
    fx: torch.Tensor,
    fy: torch.Tensor,
    cx: float,
    cy: float,
    h: int,
    w: int,
) -> torch.Tensor:
    fx = fx.reshape(-1)
    fy = fy.reshape(-1)
    cx_t = torch.full_like(fx, float(cx) * float(w))
    cy_t = torch.full_like(fy, float(cy) * float(h))
    zeros = torch.zeros_like(fx)
    ones = torch.ones_like(fx)
    return torch.stack([fx, zeros, cx_t, zeros, fy, cy_t, zeros, zeros, ones], dim=-1).view(
        -1, 3, 3
    )


class Pi3Backbone(DepthBackbone):
    name = "Pi3"
    patch_size = 14
    # NVS consumes concatenated post-attention local/global decoder features.
    feat_dim = 2048

    def __init__(self, ckpt_path: str) -> None:
        super().__init__()
        self.core = Pi3().eval()
        weight = load_file(str(ckpt_path))
        self.core.load_state_dict(weight, strict=True)
        self.core.requires_grad_(False)
        self.encoder_output_layer = 23
        self.decoder_feature_layers = (8, 16, 26, 34)
        self.conf_threshold = 0.1
        if self.encoder_output_layer < 0 or self.encoder_output_layer >= len(
            self.core.encoder.blocks
        ):
            raise ValueError(
                "Pi3 encoder_output_layer is out of range: "
                f"layer={self.encoder_output_layer}, depth={len(self.core.encoder.blocks)}."
            )
        if len(self.decoder_feature_layers) != 4:
            raise ValueError(
                "Pi3Backbone requires exactly 4 decoder feature stages, "
                f"got {self.decoder_feature_layers}."
            )
        if tuple(sorted(self.decoder_feature_layers)) != self.decoder_feature_layers:
            raise ValueError(
                "Pi3 decoder_feature_layers must be ordered shallow-to-deep, "
                f"got {self.decoder_feature_layers}."
            )
        invalid_decoder_layers = [
            idx
            for idx in self.decoder_feature_layers
            if idx < 0 or idx % 2 != 0 or idx + 1 >= len(self.core.decoder)
        ]
        if invalid_decoder_layers:
            raise ValueError(
                "Pi3 decoder_feature_layers must be even local blocks followed by a global block; "
                f"invalid={invalid_decoder_layers}, decoder_depth={len(self.core.decoder)}."
            )

    def _denormalize_input(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
        return (x * std + mean).clamp(0.0, 1.0)

    def _recover_intrinsics(
        self, local_points: torch.Tensor, conf: torch.Tensor, h: int, w: int
    ) -> torch.Tensor:
        mask = torch.sigmoid(conf[..., 0]) > self.conf_threshold
        focal, _ = recover_focal_shift(local_points, mask)
        aspect = float(w) / float(h)
        diag_term = (1.0 + aspect * aspect) ** 0.5
        fx_norm = focal / 2.0 * diag_term / aspect
        fy_norm = focal / 2.0 * diag_term
        k = _intrinsics_from_focal_center(
            fx=fx_norm * float(w),
            fy=fy_norm * float(h),
            cx=0.5,
            cy=0.5,
            h=h,
            w=w,
        )
        return k.view(*local_points.shape[:2], 3, 3).to(
            device=local_points.device, dtype=local_points.dtype
        )

    @torch.no_grad()
    def forward_views(self, views_rgb: torch.Tensor) -> BackboneOutput:
        raw = self._denormalize_input(views_rgb)
        b, s, _, h, w = raw.shape
        ph, pw = h // self.patch_size, w // self.patch_size
        imgs = (raw - self.core.image_mean.to(raw)) / self.core.image_std.to(raw)
        imgs_flat = imgs.reshape(b * s, 3, h, w)

        enc_feats = self.core.encoder.get_intermediate_layers(
            imgs_flat,
            n=(self.encoder_output_layer,),
            reshape=False,
            return_class_token=False,
            norm=True,
        )
        hidden, pos, decoder_feats = self.core.decode(
            enc_feats[0],
            s,
            h,
            w,
            target_view_mask=None,
            apply_target_view_attn_mask=None,
            intermediate_local_block_indices=self.decoder_feature_layers,
        )

        point_hidden = self.core.point_decoder(hidden, xpos=pos).float()
        conf_hidden = self.core.conf_decoder(hidden, xpos=pos).float()
        camera_hidden = self.core.camera_decoder(hidden, xpos=pos).float()
        ret = self.core.point_head([point_hidden[:, self.core.patch_start_idx :]], (h, w)).reshape(
            b, s, h, w, -1
        )
        xy, z = ret.split([2, 1], dim=-1)
        z = torch.exp(z)
        local_points = torch.cat([xy * z, z], dim=-1)
        conf = self.core.conf_head([conf_hidden[:, self.core.patch_start_idx :]], (h, w)).reshape(
            b, s, h, w, -1
        )
        c2w = self.core.camera_head(camera_hidden[:, self.core.patch_start_idx :], ph, pw).reshape(
            b, s, 4, 4
        )
        w2c = affine_inverse(c2w)[:, :, :3, :]
        intr = self._recover_intrinsics(local_points, conf, h, w)

        hidden = hidden.reshape(b, s, hidden.shape[1], hidden.shape[2]).detach()
        pos = pos.reshape(b, s, pos.shape[1], pos.shape[2]).detach()
        patch_tokens = [feat[:, :, self.core.patch_start_idx :].detach() for feat in decoder_feats]
        expected_patch_tokens = ph * pw
        if any(int(tok.shape[2]) != expected_patch_tokens for tok in patch_tokens):
            shapes = [tuple(tok.shape) for tok in patch_tokens]
            raise RuntimeError(
                f"Pi3 decoder NVS patch-token count mismatch: expected {expected_patch_tokens}, got {shapes}."
            )
        feats = [(tok, hidden, pos) for tok in patch_tokens]
        return BackboneOutput(
            x=views_rgb,
            feats=feats,
            depth0=z[..., 0].clamp(1e-4, 1e4),
            extrinsics0=w2c,
            intrinsics0=intr,
        )

    def make_depth_head(self):
        return Pi3DepthHead(
            point_decoder=deepcopy(self.core.point_decoder),
            point_head=deepcopy(self.core.point_head),
            patch_start_idx=int(self.core.patch_start_idx),
        )
