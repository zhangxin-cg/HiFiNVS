from __future__ import annotations

import copy

import torch
import torch.nn as nn
from addict import Dict
from depth_anything_3.model.utils.transform import extri_intri_to_pose_encoding
from depth_anything_3.utils.geometry import affine_inverse

from .attention import CrossAttentionReadBlock
from .evidence import _prepare_feedback
from .geometry import (
    _autocast_context,
    _intrinsics_to_vec,
    compose_bounded_intrinsics,
    compose_bounded_se3,
)
from .image_features import FrozenResNet18ImageFeatures


class SourceCameraUpdater(nn.Module):
    def __init__(
        self,
        *,
        image_feature_ckpt_path: str,
    ) -> None:
        super().__init__()
        self.patch_size = 14
        self.subgrid = 7
        self.dim = 256
        self.slot_dim = 64
        self.pe_dim = 64
        self.max_observation_views = 12
        self.min_coverage = 0.1
        self.depth_rel_thresh = 0.1
        self.max_rot_deg = 10.0
        self.max_trans_rel = 0.1
        self.max_focal_log = 0.15
        self.max_principal_norm = 0.04
        # Inference batch sizes are independent of the checkpoint configuration.
        self.query_chunk = 4096
        self.evidence_chunk = 16384
        self.cross_attn_chunk = 2**31 - 1
        self.high_dim_dtype = "bf16"

        self.image_feature = FrozenResNet18ImageFeatures(image_feature_ckpt_path)
        self.feat0_proj = nn.Linear(64, self.slot_dim)
        self.feat1_proj = nn.Linear(64, self.slot_dim)
        self.feat2_proj = nn.Linear(128, self.slot_dim)
        self.rgb_proj = nn.Linear(3, self.slot_dim)
        self.res0_proj = nn.Linear(64, self.slot_dim, bias=True)
        self.res1_proj = nn.Linear(64, self.slot_dim, bias=True)
        self.res2_proj = nn.Linear(128, self.slot_dim, bias=True)
        self.rgb_res_proj = nn.Linear(3, self.slot_dim, bias=True)
        self.ray_proj = nn.Linear(9, self.slot_dim)
        self.pe_proj = nn.Linear(self.pe_dim, self.slot_dim)
        self.mask_proj = nn.Linear(1, self.slot_dim)

        slot_flat_dim = self.subgrid * self.subgrid * (self.slot_dim + 1)
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(slot_flat_dim),
            nn.Linear(slot_flat_dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
        )
        self.evidence_norm = nn.LayerNorm(self.dim)
        self.cross_blocks = nn.ModuleList([CrossAttentionReadBlock(self.dim, 8) for _ in range(2)])
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.dim,
            nhead=8,
            dim_feedforward=self.dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_blocks = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(2)])

        self.cam_query = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.cam0_proj = nn.Sequential(
            nn.Linear(9, self.dim), nn.GELU(), nn.Linear(self.dim, self.dim)
        )
        self.cam_read_blocks = nn.ModuleList(
            [CrossAttentionReadBlock(self.dim, 8) for _ in range(2)]
        )
        view_layer = nn.TransformerEncoderLayer(
            d_model=self.dim,
            nhead=8,
            dim_feedforward=self.dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.view_mixer = nn.TransformerEncoder(view_layer, num_layers=1)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, 6),
        )
        self.k0_proj = nn.Sequential(
            nn.Linear(4, self.dim), nn.GELU(), nn.Linear(self.dim, self.dim)
        )
        self.k_delta_head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, 4),
        )
        nn.init.normal_(self.delta_head[-1].weight, mean=0.0, std=3e-4)
        nn.init.zeros_(self.delta_head[-1].bias)
        nn.init.zeros_(self.k_delta_head[-1].weight)
        nn.init.zeros_(self.k_delta_head[-1].bias)

    def _active_high_dim_dtype(self, device: torch.device) -> torch.dtype:
        if self.high_dim_dtype == "bf16" and device.type == "cuda":
            return torch.bfloat16
        return torch.float32

    def _high_dim_autocast(self, device: torch.device):
        return _autocast_context(device, self._active_high_dim_dtype(device))

    def _cross_block_chunked(
        self,
        block: CrossAttentionReadBlock,
        x: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: torch.Tensor,
        *,
        batch: int,
        source_views: int,
        patches: int,
    ) -> torch.Tensor:
        flat = x.reshape(batch * source_views * patches, 1, self.dim)
        outs = []
        for q0 in range(0, int(flat.shape[0]), self.cross_attn_chunk):
            q1 = min(q0 + self.cross_attn_chunk, int(flat.shape[0]))
            outs.append(block(flat[q0:q1], kv[q0:q1], key_padding_mask=key_padding_mask[q0:q1]))
        return torch.cat(outs, dim=0).reshape(batch, source_views, patches, self.dim)

    def forward(
        self,
        *,
        source_rgb,
        target_rgb,
        render_rgb0,
        source_means_world,
        target_depth,
        cam0_w2c,
        source_intrinsics,
        target_w2c,
        target_intrinsics,
        residual_scale_target_w2c,
    ):
        q_src, y_proj, cand_valid, patch_pe, cam0, scale = _prepare_feedback(
            self,
            source_rgb=source_rgb,
            target_rgb=target_rgb,
            render_rgb0=render_rgb0,
            source_means_world=source_means_world,
            target_depth=target_depth,
            cam0_w2c=cam0_w2c,
            source_intrinsics=source_intrinsics,
            target_w2c=target_w2c,
            target_intrinsics=target_intrinsics,
            residual_scale_target_w2c=residual_scale_target_w2c,
        )
        b, s, p, _ = q_src.shape
        h, w = source_rgb.shape[-2:]
        high_dim_dtype = self._active_high_dim_dtype(source_rgb.device)
        with self._high_dim_autocast(source_rgb.device):
            x = q_src
            k_eff = int(y_proj.shape[3])
            kv = y_proj.reshape(b * s * p, k_eff, self.dim)
            kpm = ~cand_valid.reshape(b * s * p, k_eff)
            for block_index, (cross_block, self_block) in enumerate(
                zip(self.cross_blocks, self.self_blocks, strict=True)
            ):
                x = self._cross_block_chunked(
                    cross_block,
                    x,
                    kv,
                    kpm,
                    batch=b,
                    source_views=s,
                    patches=p,
                )
                if block_index == 0:
                    x = x + patch_pe
                x = self_block(x.reshape(b * s, p, self.dim)).reshape(b, s, p, self.dim)
            z = x.to(dtype=high_dim_dtype)
        del x, q_src, y_proj, kv, kpm, patch_pe

        return self._decode_cameras(
            z=z,
            cam0=cam0,
            source_intrinsics=source_intrinsics,
            target_intrinsics=target_intrinsics,
            scale=scale,
            image_h=h,
            image_w=w,
        )

    def _decode_cameras(
        self,
        *,
        z,
        cam0,
        source_intrinsics,
        target_intrinsics,
        scale,
        image_h: int,
        image_w: int,
    ) -> Dict:
        b, s, p, _ = z.shape
        h, w = image_h, image_w
        high_dim_dtype = self._active_high_dim_dtype(z.device)
        cam0_c2w = affine_inverse(cam0.detach())
        cam0_enc = extri_intri_to_pose_encoding(
            cam0_c2w, source_intrinsics.detach(), (h, w)
        ).float()
        with self._high_dim_autocast(z.device):
            c = self.cam_query.to(dtype=high_dim_dtype).expand(b, s, -1) + self.cam0_proj(cam0_enc)
            for block in self.cam_read_blocks:
                c_flat = c.reshape(b * s, 1, self.dim)
                z_flat = z.reshape(b * s, p, self.dim)
                c = block(c_flat, z_flat).reshape(b, s, self.dim)
            c = self.view_mixer(c)
            raw_delta = self.delta_head(c).float()
        cam1, _ = compose_bounded_se3(
            cam0,
            raw_delta,
            scene_scale=scale,
            max_rot_deg=self.max_rot_deg,
            max_trans_rel=self.max_trans_rel,
        )
        k0_vec = _intrinsics_to_vec(source_intrinsics[:, 0], h, w)
        with self._high_dim_autocast(z.device):
            k_token = c.mean(dim=1) + self.k0_proj(k0_vec)
            raw_delta_k = self.k_delta_head(k_token).float()
        source_intrinsics1, target_intrinsics1, _ = compose_bounded_intrinsics(
            source_intrinsics,
            target_intrinsics,
            raw_delta_k,
            image_h=h,
            image_w=w,
            max_focal_log=self.max_focal_log,
            max_principal_norm=self.max_principal_norm,
        )
        return Dict(
            cam1_w2c=cam1,
            source_intrinsics1=source_intrinsics1,
            target_intrinsics1=target_intrinsics1,
        )
