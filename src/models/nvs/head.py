"""Decode multi-view features into depth and Gaussian attributes."""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Sequence

import torch
import torch.nn as nn
from depth_anything_3.model.dualdpt import DualDPT
from depth_anything_3.model.gs_adapter import GaussianAdapter
from depth_anything_3.model.gsdpt import GSDPT
from depth_anything_3.specs import Gaussians
from depth_anything_3.utils.geometry import as_homogeneous

from ..rgga.refiner import DualScaleGeometryRefiner, LayerTokenItem
from .decoder import (
    DepthFusionOpacitySHHead,
    build_depth_fusion_opacity_sh_head,
)
from .gaussian_adapter import DepthFusionOpacitySHAdapter

_SH_C0 = 0.2820947917738781


def _fp32_autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=False)
    return nullcontext()


class LocalAwareGaussian(nn.Module):
    """Fixed depth-fusion Opacity-SH2 decoder with one 3DGS output path."""

    def __init__(
        self,
        depth_refine_head: nn.Module,
        native_feat_dim: int,
        feat_dim: int,
        gsdpt_chunk_size: int,
    ) -> None:
        super().__init__()
        self.patch_size = 14
        self.gsdpt_chunk_size = int(max(1, gsdpt_chunk_size))
        self.opacity_sh_dim = 9
        self.log_depth_residual_limit = 2.302585093

        self.token_levels = 4
        self.selected_layers = (0, 1, 2, 3)
        self.native_feat_dim = int(native_feat_dim)
        self.feature_dim = int(feat_dim)
        if self.native_feat_dim <= 0 or self.feature_dim <= 0:
            raise ValueError("Feature dimensions must be positive")
        self.feature_projs = None
        if self.native_feat_dim != self.feature_dim:
            self.feature_projs = nn.ModuleList(
                [
                    nn.Linear(self.native_feat_dim, self.feature_dim, bias=False)
                    for _ in range(self.token_levels)
                ]
            )

        # All backbones share the DA3-Giant Gaussian decoder architecture.
        canonical_adapter = GaussianAdapter(
            sh_degree=2,
            pred_color=False,
            pred_offset_depth=True,
            pred_offset_xy=True,
            gaussian_scale_min=1e-5,
            gaussian_scale_max=30.0,
        )
        legacy_head = GSDPT(
            dim_in=3072,
            output_dim=canonical_adapter.d_in + 1,
            features=256,
            out_channels=(256, 512, 1024, 1024),
            pos_embed=True,
        )
        raw_dim = int(canonical_adapter.d_in)
        self._convert_gsdpt_head_to_sh_opacity(
            legacy_head, raw_dim=raw_dim, opacity_dim=self.opacity_sh_dim
        )
        self.gs_head = build_depth_fusion_opacity_sh_head(
            legacy_head,
            grid_stride=1,
            legacy_raw_dim=raw_dim,
            opacity_dim=self.opacity_sh_dim,
        )
        self._adapt_gsdpt_input_dim(self.gs_head, self.feature_dim)
        self.gs_adapter = DepthFusionOpacitySHAdapter(
            sh_degree=canonical_adapter.sh_degree,
            log_depth_residual_limit=self.log_depth_residual_limit,
            gaussian_scale_min=canonical_adapter.gaussian_scale_min,
            gaussian_scale_max=canonical_adapter.gaussian_scale_max,
        )

        self.refiner = DualScaleGeometryRefiner(token_dim=self.feature_dim)

        self.depth_refine_pre = depth_refine_head
        self.depth_key = str(getattr(depth_refine_head, "head_main", "depth"))
        supports_main_feature = isinstance(depth_refine_head, DualDPT) or bool(
            getattr(depth_refine_head, "supports_main_feature", False)
        )
        if not supports_main_feature:
            raise TypeError("HiFiNVS NVS depth head must expose its 32-channel main feature")
        if (
            isinstance(depth_refine_head, DualDPT)
            and str(getattr(depth_refine_head, "activation", "")).lower() == "exp"
        ):
            depth_refine_head.activation = "bounded_exp"

    @staticmethod
    def _migrate_scalar_opacity_final_conv(
        loaded: torch.Tensor,
        current: torch.Tensor,
        raw_dim: int,
        opacity_dim: int,
    ) -> torch.Tensor | None:
        if loaded.ndim != current.ndim or tuple(loaded.shape[1:]) != tuple(current.shape[1:]):
            return None
        if int(loaded.shape[0]) != raw_dim + 1 or int(current.shape[0]) != raw_dim + opacity_dim:
            return None
        migrated = current.detach().clone()
        migrated[:raw_dim] = loaded[:raw_dim].to(device=current.device, dtype=current.dtype)
        migrated[raw_dim:] = 0
        migrated[raw_dim] = loaded[raw_dim].to(device=current.device, dtype=current.dtype) / _SH_C0
        return migrated

    @classmethod
    def _convert_gsdpt_head_to_sh_opacity(
        cls, gs_head: nn.Module, raw_dim: int, opacity_dim: int
    ) -> None:
        final = gs_head.scratch.output_conv2[-1]
        if not isinstance(final, nn.Conv2d):
            raise TypeError("Expected DA3 GS final projection to be Conv2d")
        new_final = nn.Conv2d(
            final.in_channels,
            int(raw_dim) + int(opacity_dim),
            kernel_size=final.kernel_size,
            stride=final.stride,
            padding=final.padding,
            dilation=final.dilation,
            groups=final.groups,
            bias=final.bias is not None,
            padding_mode=final.padding_mode,
        ).to(device=final.weight.device, dtype=final.weight.dtype)
        with torch.no_grad():
            new_final.weight.zero_()
            migrated = cls._migrate_scalar_opacity_final_conv(
                final.weight, new_final.weight, raw_dim, opacity_dim
            )
            if migrated is None:
                raise ValueError("Cannot convert DA3 scalar opacity projection")
            new_final.weight.copy_(migrated)
            if final.bias is not None:
                new_final.bias.zero_()
                migrated_bias = cls._migrate_scalar_opacity_final_conv(
                    final.bias, new_final.bias, raw_dim, opacity_dim
                )
                if migrated_bias is None:
                    raise ValueError("Cannot convert DA3 scalar opacity bias")
                new_final.bias.copy_(migrated_bias)
        gs_head.scratch.output_conv2[-1] = new_final
        gs_head.out_dim = int(raw_dim) + int(opacity_dim)
        gs_head.has_conf = True
        gs_head.conf_dim = int(opacity_dim)
        gs_head.conf_activation = "linear"

    @staticmethod
    def _adapt_gsdpt_input_dim(gs_head: nn.Module, token_dim: int) -> bool:
        projects = getattr(gs_head, "projects", None)
        if not isinstance(projects, nn.ModuleList) or len(projects) == 0:
            return False
        if int(projects[0].in_channels) == int(token_dim):
            return False
        new_projects = nn.ModuleList()
        for old in projects:
            if int(old.groups) != 1:
                raise ValueError("Cannot adapt grouped GS-DPT projection")
            new_projects.append(
                nn.Conv2d(
                    int(token_dim),
                    int(old.out_channels),
                    kernel_size=old.kernel_size,
                    stride=old.stride,
                    padding=old.padding,
                    dilation=old.dilation,
                    groups=1,
                    bias=old.bias is not None,
                    padding_mode=old.padding_mode,
                ).to(device=old.weight.device, dtype=old.weight.dtype)
            )
        gs_head.projects = new_projects
        norm = getattr(gs_head, "norm", None)
        if isinstance(norm, nn.LayerNorm):
            gs_head.norm = nn.LayerNorm(
                int(token_dim),
                eps=norm.eps,
                elementwise_affine=norm.elementwise_affine,
            ).to(device=norm.weight.device, dtype=norm.weight.dtype)
        return True

    @staticmethod
    def _split_feat_item(
        item: torch.Tensor | Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, Sequence[torch.Tensor] | None]:
        if isinstance(item, (tuple, list)):
            return item[0], item[1:]
        return item, None

    def _replace_tokens(
        self,
        feats: List[torch.Tensor | Sequence[torch.Tensor]],
        layer_idx: int,
        new_tokens: torch.Tensor,
    ) -> List[torch.Tensor | Sequence[torch.Tensor]]:
        output = list(feats)
        _, extras = self._split_feat_item(feats[layer_idx])
        output[layer_idx] = new_tokens if extras is None else (new_tokens, *extras)
        return output

    def _project_feature_tokens(
        self, feats: List[torch.Tensor | Sequence[torch.Tensor]]
    ) -> List[torch.Tensor | Sequence[torch.Tensor]]:
        if self.feature_projs is None:
            return feats
        if len(feats) != self.token_levels:
            raise ValueError(f"Expected {self.token_levels} feature levels, got {len(feats)}")
        output = list(feats)
        for index in range(self.token_levels):
            tokens, extras = self._split_feat_item(feats[index])
            if tokens.ndim != 4 or int(tokens.shape[-1]) != self.native_feat_dim:
                raise ValueError(
                    f"Feature level {index} must be [B,S,N,{self.native_feat_dim}], "
                    f"got {tuple(tokens.shape)}"
                )
            projected = self.feature_projs[index](tokens)
            output[index] = projected if extras is None else (projected, *extras)
        return output

    def _collect_layer_items(
        self,
        feats: List[torch.Tensor | Sequence[torch.Tensor]],
        batch: int,
        views: int,
        patch_tokens: int,
        channels: int,
    ) -> list[LayerTokenItem]:
        items: list[LayerTokenItem] = []
        for layer_index, item in enumerate(feats):
            tokens, _ = self._split_feat_item(item)
            if tokens.ndim != 4:
                continue
            if (
                tuple(tokens.shape[:2])
                != (
                    batch,
                    views,
                )
                or int(tokens.shape[2]) < patch_tokens
            ):
                continue
            if int(tokens.shape[-1]) != channels:
                raise ValueError(f"Token dimension mismatch at feature level {layer_index}")
            patch = tokens[:, :, :patch_tokens].reshape(batch, views * patch_tokens, channels)
            items.append(
                LayerTokenItem(
                    layer_index=layer_index,
                    full_tokens=tokens,
                    patch_tokens=patch,
                )
            )
        if len(items) < self.token_levels:
            raise ValueError("The fixed refiner requires all four feature levels")
        return items[-self.token_levels :]

    def forward(
        self,
        *,
        feats: List[torch.Tensor | Sequence[torch.Tensor]],
        images: torch.Tensor,
        depth: torch.Tensor,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        h: int,
        w: int,
        depth_stage1: torch.Tensor,
        depth_feature: torch.Tensor,
    ) -> dict[str, Gaussians]:
        feats = self._project_feature_tokens(feats)
        last_tokens, _ = self._split_feat_item(feats[-1])
        if last_tokens.ndim != 4:
            raise ValueError(f"Expected [B,S,N,C] tokens, got {tuple(last_tokens.shape)}")
        batch, views, token_count, channels = last_tokens.shape
        patch_h, patch_w = h // self.patch_size, w // self.patch_size
        patch_tokens = patch_h * patch_w
        if token_count < patch_tokens:
            raise ValueError(f"Expected at least {patch_tokens} patch tokens, got {token_count}")
        if depth_stage1 is None or depth_feature is None:
            raise ValueError("HiFiNVS NVS requires depth_stage1 and its dense feature")
        depth_stage1 = depth_stage1.to(depth.dtype)

        cameras = as_homogeneous(extrinsics)
        cameras_fp32 = cameras.float()
        intrinsics_fp32 = intrinsics.float()
        layer_items = self._collect_layer_items(feats, batch, views, patch_tokens, channels)
        refined = self.refiner(
            layer_items=layer_items,
            depth_for_graph=depth_stage1.detach().float(),
            extrinsics_w2c=cameras_fp32,
            intrinsics=intrinsics_fp32,
            image_h=h,
            image_w=w,
        )
        refined_feats = list(feats)
        for layer_index, new_tokens in refined:
            refined_feats = self._replace_tokens(refined_feats, layer_index, new_tokens)

        if not isinstance(self.gs_head, DepthFusionOpacitySHHead):
            raise TypeError("HiFiNVS NVS is missing its Opacity-SH head")
        decoded = self.gs_head(
            feats=refined_feats,
            height=h,
            width=w,
            images=images,
            depth_feature=depth_feature,
            chunk_size=self.gsdpt_chunk_size,
        )
        raw_gaussians = torch.nan_to_num(decoded.raw_gs, nan=0.0, posinf=0.0, neginf=0.0)
        if int(raw_gaussians.shape[-1]) != int(self.gs_adapter.d_in):
            raise ValueError("Opacity-SH head and adapter channel counts disagree")
        opacity_sh = decoded.opacity_sh
        if int(opacity_sh.shape[-1]) != self.opacity_sh_dim:
            raise ValueError("HiFiNVS NVS requires nine opacity SH coefficients")
        depth_log_residual = torch.nan_to_num(
            decoded.depth_log_residual,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        with _fp32_autocast_context(cameras.device):
            opacity = opacity_sh.unsqueeze(-1)
            gaussians = self.gs_adapter(
                extrinsics=cameras.float(),
                intrinsics=intrinsics.float(),
                depths=depth_stage1.float(),
                opacities=opacity,
                raw_gaussians=raw_gaussians,
                depth_log_residual=depth_log_residual,
                image_shape=(h, w),
            )
        return {"gaussians": gaussians}
