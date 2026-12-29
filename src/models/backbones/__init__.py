from __future__ import annotations

from .base import BackboneOutput, DepthBackbone
from .da3 import DA3Backbone
from .vggt import VGGTBackbone


def build_depth_backbone(cfg) -> DepthBackbone:
    name = str(cfg["name"])
    if name == "Da3":
        return DA3Backbone(ckpt_path=str(cfg["ckpt_path"]))
    if name == "Pi3":
        from .pi3 import Pi3Backbone

        return Pi3Backbone(ckpt_path=str(cfg["ckpt_path"]))
    if name == "VGGT":
        return VGGTBackbone(ckpt_path=str(cfg["ckpt_path"]))
    raise ValueError(f"Unsupported depth_backbone.name={name!r}. Expected Da3, Pi3, or VGGT.")


__all__ = [
    "BackboneOutput",
    "DepthBackbone",
    "DA3Backbone",
    "VGGTBackbone",
    "build_depth_backbone",
]
