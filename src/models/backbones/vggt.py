from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead
from vggt.models.aggregator import Aggregator

from ..nvs.depth_heads import VGGTDepthHead, _check_patch_aligned, _depth_to_bshw
from .base import BackboneOutput, DepthBackbone


class _VGGTInferenceCore(nn.Module):
    """VGGT modules used by HiFiNVS."""

    def __init__(self) -> None:
        super().__init__()
        self.aggregator = Aggregator()
        self.camera_head = CameraHead(dim_in=2048)
        self.depth_head = DPTHead(
            dim_in=2048,
            output_dim=2,
            activation="exp",
            conf_activation="expp1",
        )


def _load_local_state_dict(path: str) -> dict[str, torch.Tensor]:
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"VGGT checkpoint not found at {ckpt_path}. Download it with "
            "`hifinvs-download-backbones --only vggt --root ./backbones` and pass "
            "`./backbones/vggt/model.pt`."
        )
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("model", "state_dict"):
            nested = state.get(key, None)
            if isinstance(nested, dict):
                state = nested
                break
    if not isinstance(state, dict):
        raise ValueError(
            f"Unsupported VGGT checkpoint format at {ckpt_path}: expected a state dict."
        )
    if state and all(str(k).startswith("module.") for k in state.keys()):
        state = {str(k)[7:]: v for k, v in state.items()}
    return state


def _denormalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    return (x * std + mean).clamp(0.0, 1.0)


class VGGTBackbone(DepthBackbone):
    name = "VGGT"
    patch_size = 14
    feat_dim = 2048

    def __init__(self, ckpt_path: str) -> None:
        super().__init__()
        self.core = _VGGTInferenceCore().eval()
        state = _load_local_state_dict(ckpt_path)
        state = {
            key: value
            for key, value in state.items()
            if not key.startswith(("point_head.", "track_head."))
        }
        self.core.load_state_dict(state, strict=True)
        self.core.requires_grad_(False)
        self.feature_layers = (4, 11, 17, 23)
        depth_idx = tuple(int(x) for x in self.core.depth_head.intermediate_layer_idx)
        if self.feature_layers != depth_idx:
            raise ValueError(
                f"VGGT feature_layers must match DPTHead.intermediate_layer_idx {depth_idx}; got {self.feature_layers}."
            )

    @torch.no_grad()
    def forward_views(self, views_rgb: torch.Tensor) -> BackboneOutput:
        raw = _denormalize_imagenet(views_rgb)
        _, _, _, h, w = raw.shape
        _check_patch_aligned(h, w, self.patch_size)
        aggregated_tokens_list, patch_start_idx = self.core.aggregator(
            raw,
            target_view_mask=None,
            apply_target_view_attn_mask=None,
        )
        feats = []
        raw_detached = raw.detach()
        for layer_idx in self.feature_layers:
            full_tokens = aggregated_tokens_list[layer_idx]
            if full_tokens is None:
                raise ValueError(f"VGGT aggregator did not cache required layer {layer_idx}.")
            full_tokens = full_tokens.detach()
            patch_tokens = full_tokens[:, :, patch_start_idx:].detach()
            feats.append(
                (patch_tokens, full_tokens, int(layer_idx), int(patch_start_idx), raw_detached)
            )

        depth, _ = self.core.depth_head(
            aggregated_tokens_list, images=raw, patch_start_idx=patch_start_idx
        )
        pose_enc = self.core.camera_head(aggregated_tokens_list)[-1]
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        extrinsics0, intrinsics0 = pose_encoding_to_extri_intri(pose_enc, image_size_hw=(h, w))
        return BackboneOutput(
            x=views_rgb,
            feats=feats,
            depth0=_depth_to_bshw(depth),
            extrinsics0=extrinsics0,
            intrinsics0=intrinsics0,
        )

    def make_depth_head(self):
        if self.core.depth_head is None:
            raise ValueError("VGGT depth head is required for NVS d1 initialization.")
        return VGGTDepthHead(self.core.depth_head)
