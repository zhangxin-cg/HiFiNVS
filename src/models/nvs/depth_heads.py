from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class Pi3DepthHead(nn.Module):
    main_feature_channels = 32

    def __init__(
        self,
        point_decoder: nn.Module,
        point_head: nn.Module,
        patch_start_idx: int,
    ) -> None:
        super().__init__()
        self.point_decoder = point_decoder
        self.patch_start_idx = int(patch_start_idx)
        self.head_main = "depth_stage1"
        self.supports_main_feature = True
        # The Pi3 depth branch exposes 3 native + 29 learned channels.
        point_proj = getattr(point_head, "proj", None)
        patch_size = int(getattr(point_head, "patch_size", 0))
        if not isinstance(point_proj, nn.Linear) or patch_size <= 0:
            raise TypeError("Pi3DepthHead requires the native LinearPts3d point head.")
        patch_area = patch_size * patch_size
        if int(point_proj.out_features) != 3 * patch_area:
            raise ValueError(
                "Pi3 point-head layout changed: expected 3*patch_size^2 outputs, "
                f"got {point_proj.out_features}."
            )
        self.patch_size = patch_size
        self.point_head = point_head
        self.depth_feature_proj = nn.Linear(
            int(point_proj.in_features), self.main_feature_channels - 3, bias=True
        )
        self.depth_log_residual = nn.Conv2d(self.main_feature_channels, 1, kernel_size=1, bias=True)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.depth_feature_proj.weight)
            self.depth_feature_proj.bias.zero_()
            self.depth_log_residual.weight.zero_()
            self.depth_log_residual.bias.zero_()

    @staticmethod
    def _hidden_pos_from_feats(feats) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        item = feats[-1]
        if not isinstance(item, (tuple, list)) or len(item) < 3:
            raise ValueError("Pi3DepthHead requires Pi3 feats as (tokens, hidden, pos).")
        hidden = item[1]
        pos = item[2]
        if hidden.ndim != 4 or pos.ndim != 4:
            raise ValueError(f"Expected hidden/pos [B,S,N,C], got {hidden.shape} / {pos.shape}")
        b, s = int(hidden.shape[0]), int(hidden.shape[1])
        hidden = hidden.reshape(b * s, hidden.shape[2], hidden.shape[3])
        pos = pos.reshape(b * s, pos.shape[2], pos.shape[3])
        return hidden, pos, b, s

    def forward(
        self,
        feats,
        h: int,
        w: int,
        patch_start_idx: int = 0,
        chunk_size: int | None = None,
        return_main_feature: bool = False,
    ):
        del patch_start_idx, chunk_size
        hidden, pos, b, s = self._hidden_pos_from_feats(feats)
        point_hidden = self.point_decoder(hidden, xpos=pos).float()
        patch_tokens = point_hidden[:, self.patch_start_idx :]
        ph, pw = h // self.patch_size, w // self.patch_size
        expected_tokens = ph * pw
        if int(patch_tokens.shape[1]) != expected_tokens:
            raise ValueError(
                f"Pi3 depth feature expects {expected_tokens} patch tokens for {h}x{w}, "
                f"got {patch_tokens.shape[1]}."
            )
        ret = self.point_head([patch_tokens], (h, w)).reshape(b, s, h, w, 3)
        patch_feature = self.depth_feature_proj(patch_tokens)
        patch_feature = patch_feature.transpose(1, 2).reshape(
            b * s, self.main_feature_channels - 3, ph, pw
        )
        patch_feature = F.interpolate(
            patch_feature,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        native_dense = ret.reshape(b * s, h, w, 3).permute(0, 3, 1, 2)
        feature = torch.cat([native_dense, patch_feature], dim=1)
        log_depth = ret[..., 2] + self.depth_log_residual(feature).reshape(b, s, h, w)
        depth = torch.exp(log_depth).clamp(1e-4, 1e4)
        outputs = {self.head_main: depth}
        if return_main_feature:
            outputs[f"{self.head_main}_feature"] = feature.reshape(
                b, s, self.main_feature_channels, h, w
            )
        return outputs


def _depth_to_bshw(depth: torch.Tensor) -> torch.Tensor:
    if depth.ndim == 5 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    elif depth.ndim == 5 and depth.shape[2] == 1:
        depth = depth[:, :, 0]
    if depth.ndim != 4:
        raise ValueError(
            f"Expected VGGT depth layout [B,S,H,W] or [B,S,H,W,1], got {tuple(depth.shape)}"
        )
    return (
        torch.nan_to_num(depth.float(), nan=1e-4, posinf=1e4, neginf=1e-4)
        .clamp(1e-4, 1e4)
        .to(depth.dtype)
    )


def _check_patch_aligned(h: int, w: int, patch_size: int) -> None:
    if int(h) % int(patch_size) != 0 or int(w) % int(patch_size) != 0:
        raise ValueError(
            f"VGGT requires image size divisible by patch_size={patch_size}; got H={h}, W={w}. "
            "VGGT DPTHead reconstructs outputs on the patch grid and would otherwise change spatial size."
        )


def _reconstruct_aggregated_tokens_list(
    feats: Sequence[torch.Tensor | Sequence[torch.Tensor]],
    required_layer_idx: Sequence[int],
) -> tuple[list[torch.Tensor | None], torch.Tensor, int]:
    if not feats:
        raise ValueError("VGGT head requires non-empty feature list.")
    full_by_layer: dict[int, torch.Tensor] = {}
    patch_start_idx = None
    raw_images = None
    for item in feats:
        if not isinstance(item, (tuple, list)) or len(item) < 5:
            raise ValueError(
                "VGGT feats must be (patch_tokens, full_tokens, original_layer_idx, patch_start_idx, raw_images)."
            )
        full_tokens = item[1]
        layer_idx = int(item[2])
        item_patch_start = int(item[3])
        item_raw = item[4]
        if not torch.is_tensor(full_tokens) or full_tokens.ndim != 4:
            raise ValueError(
                f"Expected full VGGT tokens [B,S,P,C], got {type(full_tokens)} {getattr(full_tokens, 'shape', None)}"
            )
        if not torch.is_tensor(item_raw) or item_raw.ndim != 5:
            raise ValueError(
                f"Expected raw VGGT images [B,S,3,H,W], got {type(item_raw)} {getattr(item_raw, 'shape', None)}"
            )
        if patch_start_idx is None:
            patch_start_idx = item_patch_start
            raw_images = item_raw
        elif patch_start_idx != item_patch_start:
            raise ValueError(
                f"Inconsistent VGGT patch_start_idx: {patch_start_idx} vs {item_patch_start}"
            )
        full_by_layer[layer_idx] = full_tokens

    max_idx = max(max(int(i) for i in required_layer_idx), max(full_by_layer.keys()))
    aggregated_tokens_list: list[torch.Tensor | None] = [None] * (max_idx + 1)
    for layer_idx, full_tokens in full_by_layer.items():
        aggregated_tokens_list[layer_idx] = full_tokens
    missing = [int(i) for i in required_layer_idx if aggregated_tokens_list[int(i)] is None]
    if missing:
        raise ValueError(f"VGGT feats missing required DPT/camera layers: {missing}")
    assert raw_images is not None and patch_start_idx is not None
    return aggregated_tokens_list, raw_images, patch_start_idx


class VGGTDepthHead(nn.Module):
    supports_main_feature = True
    main_feature_channels = 32

    def __init__(self, depth_head: nn.Module) -> None:
        super().__init__()
        self.depth_head = deepcopy(depth_head)
        self.depth_head.requires_grad_(False)
        self.head_main = "depth_stage1"

    @property
    def intermediate_layer_idx(self):
        return self.depth_head.intermediate_layer_idx

    def forward(
        self,
        feats,
        h: int,
        w: int,
        patch_start_idx: int = 0,
        chunk_size: int | None = None,
        return_main_feature: bool = False,
    ):
        del h, w, patch_start_idx
        aggregated_tokens_list, raw_images, ps_idx = _reconstruct_aggregated_tokens_list(
            feats, self.depth_head.intermediate_layer_idx
        )
        _check_patch_aligned(
            int(raw_images.shape[-2]),
            int(raw_images.shape[-1]),
            int(self.depth_head.patch_size),
        )
        result = self.depth_head(
            aggregated_tokens_list,
            images=raw_images,
            patch_start_idx=ps_idx,
            frames_chunk_size=chunk_size,
            return_main_feature=return_main_feature,
        )
        if return_main_feature:
            depth, _, main_feature = result
        else:
            depth, _ = result
            main_feature = None
        outputs = {self.head_main: _depth_to_bshw(depth)}
        if main_feature is not None:
            outputs[f"{self.head_main}_feature"] = main_feature
        return outputs
