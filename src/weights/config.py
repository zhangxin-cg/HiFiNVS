"""Build the inference configuration for each model."""

from __future__ import annotations

from pathlib import Path

from .registry import ModelSpec


def build_model_config(
    spec: ModelSpec,
    backbone_checkpoint: Path,
) -> dict:
    backbone = {
        "name": {"da3": "Da3", "pi3": "Pi3", "vggt": "VGGT"}[spec.backbone],
        "ckpt_path": str(backbone_checkpoint),
    }
    high_resolution = spec.model_id == "da3_960p"
    return {
        "depth_backbone": backbone,
        "feature_dim": 3072 if spec.backbone in {"pi3", "vggt"} else None,
        "gsdpt_chunk_size": 2 if high_resolution else 16,
        "renderer": {
            "render_sh_degree_cap": 1,
        },
    }
