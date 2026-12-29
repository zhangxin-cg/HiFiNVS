from dataclasses import dataclass
from typing import Any

import torch
from addict import Dict


@dataclass
class Reconstruction:
    gaussians: Any
    source_w2c: torch.Tensor
    source_intrinsics: torch.Tensor
    image_size: tuple[int, int]


@dataclass
class SourceEncoding:
    """Frozen-backbone outputs shared by posed and unposed reconstruction."""

    source_rgb: torch.Tensor
    x_source: torch.Tensor
    features: list[Any]
    depth: torch.Tensor
    depth_context: Dict
    predicted_w2c: torch.Tensor
    predicted_intrinsics: torch.Tensor
    image_size: tuple[int, int]
