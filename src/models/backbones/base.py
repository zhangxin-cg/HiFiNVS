from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
from addict import Dict


@dataclass
class BackboneOutput:
    x: torch.Tensor
    feats: list[torch.Tensor | Sequence[torch.Tensor]]
    depth0: torch.Tensor
    extrinsics0: torch.Tensor
    intrinsics0: torch.Tensor

    def as_prediction_dict(self) -> Dict:
        return Dict(
            depth=self.depth0,
            extrinsics=self.extrinsics0,
            intrinsics=self.intrinsics0,
        )


class DepthBackbone(nn.Module):
    patch_size: int
    feat_dim: int
    name: str

    def forward_views(self, views_rgb: torch.Tensor) -> BackboneOutput:
        raise NotImplementedError

    def make_depth_head(self) -> nn.Module:
        raise NotImplementedError
