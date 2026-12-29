"""Fixed stride-1 depth-fusion Opacity-SH2 decoder."""

from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
import torch.nn as nn
from addict import Dict
from depth_anything_3.model.utils.head_utils import (
    create_uv_grid,
    custom_interpolate,
    position_grid_to_embed,
)


class DepthFusionOpacitySHHead(nn.Module):
    depth_feature_channels = 32
    appearance_channels = 128

    def __init__(
        self,
        template: nn.Module,
        *,
        legacy_raw_dim: int,
        opacity_dim: int,
    ) -> None:
        super().__init__()
        self.legacy_raw_dim = int(legacy_raw_dim)
        self.raw_dim = self.legacy_raw_dim - 3
        self.opacity_dim = int(opacity_dim)
        self.attribute_dim = self.raw_dim + self.opacity_dim
        self.prediction_dim = self.attribute_dim + 1
        if self.raw_dim <= 0 or self.opacity_dim != 9:
            raise ValueError("HiFiNVS head requires the Opacity-SH2 layout")

        self.patch_size = int(getattr(template, "patch_size", 14))
        self.pos_embed = bool(getattr(template, "pos_embed", True))
        self.intermediate_layer_idx = tuple(
            getattr(template, "intermediate_layer_idx", (0, 1, 2, 3))
        )
        if self.patch_size != 14 or self.intermediate_layer_idx != (0, 1, 2, 3):
            raise ValueError("HiFiNVS head requires the canonical four-level DA3 DPT")

        self.norm = deepcopy(template.norm)
        self.projects = deepcopy(template.projects)
        self.resize_layers = deepcopy(template.resize_layers)
        self.scratch = deepcopy(template.scratch)
        self.images_merger = deepcopy(template.images_merger)
        output = self.scratch.output_conv2
        if not isinstance(output, nn.Sequential) or len(output) != 3:
            raise TypeError("Expected the DA3 Conv-ReLU-Conv output head")
        first, activation, final = output
        if (
            not isinstance(first, nn.Conv2d)
            or not isinstance(activation, nn.ReLU)
            or not isinstance(final, nn.Conv2d)
            or int(first.in_channels) != self.appearance_channels
        ):
            raise TypeError("Unexpected DA3 prediction neck")
        expected_legacy_rows = self.legacy_raw_dim + self.opacity_dim
        if int(final.out_channels) != expected_legacy_rows:
            raise ValueError(
                f"Expected {expected_legacy_rows} template rows, got {int(final.out_channels)}"
            )
        self._final_projection_index = 2
        self.scratch.output_conv2[0] = self._expand_depth_input(first)
        self.scratch.output_conv2[-1] = self._make_unified_projection(final)

    @property
    def prediction_input_channels(self) -> int:
        return self.appearance_channels + self.depth_feature_channels

    def _select_active_projection_rows(self, value: torch.Tensor) -> torch.Tensor:
        expected = self.legacy_raw_dim + self.opacity_dim
        if value.ndim < 1 or int(value.shape[0]) != expected:
            raise ValueError(
                f"Expected {expected} legacy projection rows, got {tuple(value.shape)}"
            )
        return torch.cat(
            (
                value[2 : self.legacy_raw_dim - 1],
                value[self.legacy_raw_dim : self.legacy_raw_dim + self.opacity_dim],
            ),
            dim=0,
        )

    def _expand_depth_input(self, old: nn.Conv2d) -> nn.Conv2d:
        new = nn.Conv2d(
            self.prediction_input_channels,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            dilation=old.dilation,
            groups=old.groups,
            bias=old.bias is not None,
            padding_mode=old.padding_mode,
        ).to(device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, : old.in_channels].copy_(old.weight)
            if old.bias is not None:
                new.bias.copy_(old.bias)
        return new

    def _make_unified_projection(self, old: nn.Conv2d) -> nn.Conv2d:
        new = nn.Conv2d(
            old.in_channels,
            self.prediction_dim,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            dilation=old.dilation,
            groups=old.groups,
            bias=old.bias is not None,
            padding_mode=old.padding_mode,
        ).to(device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[: self.attribute_dim].copy_(self._select_active_projection_rows(old.weight))
            if old.bias is not None:
                new.bias.zero_()
                new.bias[: self.attribute_dim].copy_(self._select_active_projection_rows(old.bias))
        return new

    def forward(
        self,
        feats: Sequence[torch.Tensor | Sequence[torch.Tensor]],
        height: int,
        width: int,
        *,
        images: torch.Tensor,
        depth_feature: torch.Tensor,
        chunk_size: int,
    ) -> Dict:
        raw_feats = [item[0] if isinstance(item, (tuple, list)) else item for item in feats]
        batch, views, token_count, token_dim = raw_feats[0].shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(f"Image {(height, width)} must be divisible by {self.patch_size}")
        if tuple(images.shape) != (batch, views, 3, height, width):
            raise ValueError(f"Unexpected RGB shape {tuple(images.shape)}")
        if tuple(depth_feature.shape) != (
            batch,
            views,
            self.depth_feature_channels,
            height,
            width,
        ):
            raise ValueError(f"Unexpected depth-feature shape {tuple(depth_feature.shape)}")

        chunks = []
        for start in range(0, views, max(1, int(chunk_size))):
            end = min(start + max(1, int(chunk_size)), views)
            count = end - start
            output = self._forward_impl(
                [
                    feat[:, start:end].reshape(batch * count, token_count, token_dim)
                    for feat in raw_feats
                ],
                height,
                width,
                images[:, start:end].reshape(batch * count, 3, height, width),
                depth_feature[:, start:end].reshape(
                    batch * count,
                    self.depth_feature_channels,
                    height,
                    width,
                ),
            )
            chunks.append(
                {
                    key: value.reshape(batch, count, *value.shape[1:])
                    for key, value in output.items()
                }
            )
        if len(chunks) == 1:
            return Dict(chunks[0])
        return Dict({key: torch.cat([chunk[key] for chunk in chunks], dim=1) for key in chunks[0]})

    def _split_prediction(self, flat: torch.Tensor) -> Dict:
        if flat.ndim != 5 or int(flat.shape[2]) != self.prediction_dim:
            raise ValueError(f"Unexpected decoder shape {tuple(flat.shape)}")
        return Dict(
            raw_gs=flat[:, :, : self.raw_dim].permute(0, 1, 3, 4, 2).contiguous(),
            opacity_sh=flat[:, :, self.raw_dim : self.attribute_dim]
            .permute(0, 1, 3, 4, 2)
            .contiguous(),
            depth_log_residual=flat[:, :, self.attribute_dim],
        )

    def _forward_impl(
        self,
        feats: Sequence[torch.Tensor],
        height: int,
        width: int,
        images: torch.Tensor,
        depth_feature: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_views, _, token_dim = feats[0].shape
        patch_h, patch_w = height // self.patch_size, width // self.patch_size
        resized = []
        for stage_index, feature_index in enumerate(self.intermediate_layer_idx):
            x = feats[feature_index]
            if int(x.shape[1]) != patch_h * patch_w:
                raise ValueError(
                    f"Expected {patch_h * patch_w} patch tokens, got {int(x.shape[1])}"
                )
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(batch_views, token_dim, patch_h, patch_w)
            x = self.projects[stage_index](x)
            if self.pos_embed:
                x = self._add_pos_embed(x, width, height)
            resized.append(self.resize_layers[stage_index](x))

        dense = self._decode_appearance(resized, (height, width))
        if int(dense.shape[1]) != self.appearance_channels:
            raise RuntimeError("Unexpected appearance feature width")
        dense = dense + self.images_merger(images)
        if self.pos_embed:
            dense = self._add_pos_embed(dense, width, height)
        depth_feature = depth_feature.detach()
        if dense.shape[-2:] != depth_feature.shape[-2:]:
            raise ValueError("Appearance/depth feature grid mismatch")

        prediction_input = torch.cat((dense, depth_feature), dim=1)
        hidden = self.scratch.output_conv2[:2](prediction_input)
        final = self.scratch.output_conv2[2](hidden)
        split = self._split_prediction(final.unsqueeze(0))
        return {
            "raw_gs": split.raw_gs[0],
            "opacity_sh": split.opacity_sh[0],
            "depth_log_residual": split.depth_log_residual[0],
        }

    def _decode_appearance(
        self, feats: Sequence[torch.Tensor], shape: tuple[int, int]
    ) -> torch.Tensor:
        dense = self.scratch.output_conv1(self._fuse(feats))
        return custom_interpolate(dense, shape, mode="bilinear", align_corners=True)

    def _fuse(self, feats: Sequence[torch.Tensor]) -> torch.Tensor:
        level1, level2, level3, level4 = feats
        level1 = self.scratch.layer1_rn(level1)
        level2 = self.scratch.layer2_rn(level2)
        level3 = self.scratch.layer3_rn(level3)
        level4 = self.scratch.layer4_rn(level4)
        output = self.scratch.refinenet4(level4, size=level3.shape[2:])
        output = self.scratch.refinenet3(output, level3, size=level2.shape[2:])
        output = self.scratch.refinenet2(output, level2, size=level1.shape[2:])
        return self.scratch.refinenet1(output, level1)

    @staticmethod
    def _add_pos_embed(
        x: torch.Tensor, width: int, height: int, ratio: float = 0.1
    ) -> torch.Tensor:
        patch_width, patch_height = x.shape[-1], x.shape[-2]
        position = create_uv_grid(
            patch_width,
            patch_height,
            aspect_ratio=width / height,
            dtype=x.dtype,
            device=x.device,
        )
        position = position_grid_to_embed(position, x.shape[1]) * ratio
        return x + position.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)


def build_depth_fusion_opacity_sh_head(
    template: nn.Module,
    *,
    grid_stride: int,
    legacy_raw_dim: int,
    opacity_dim: int,
) -> DepthFusionOpacitySHHead:
    if int(grid_stride) != 1:
        raise ValueError("HiFiNVS Opacity-SH head supports only stride 1")
    return DepthFusionOpacitySHHead(
        template,
        legacy_raw_dim=legacy_raw_dim,
        opacity_dim=opacity_dim,
    )
