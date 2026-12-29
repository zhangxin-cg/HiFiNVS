from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import torch
from depth_anything_3.cfg import create_object
from omegaconf import OmegaConf
from safetensors import safe_open

from .base import BackboneOutput, DepthBackbone


def _load_da3_anyview(checkpoint: str):
    root = Path(checkpoint)
    config_path = root / "config.json"
    weights_path = root / "model.safetensors"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("model_name") != "da3nested-giant-large":
        raise RuntimeError(f"Expected DA3 Nested Giant/Large config: {config_path}")
    model_config = payload.get("config") or {}
    anyview_config = model_config.get("anyview")
    if not isinstance(anyview_config, dict):
        raise RuntimeError(f"DA3 config has no fixed anyview branch: {config_path}")
    anyview_config = deepcopy(anyview_config)
    anyview_config.pop("gs_head", None)
    anyview_config.pop("gs_adapter", None)
    core = create_object(OmegaConf.create(anyview_config))

    prefix = "model.da3."
    expected = set(core.state_dict())
    with safe_open(str(weights_path), framework="pt", device="cpu") as archive:
        keys = [
            key
            for key in archive.keys()
            if key.startswith(prefix) and key[len(prefix) :] in expected
        ]
        if not keys:
            raise RuntimeError(f"DA3 checkpoint has no {prefix!r} tensors: {weights_path}")
        state = {key[len(prefix) :]: archive.get_tensor(key) for key in keys}

    # DualDPT deliberately reuses one LayerNorm instance in all four auxiliary
    # projections. safetensors stores that shared parameter once (under level
    # 0), while nn.Module.state_dict() exposes all four aliases. Recreate only
    # those proven aliases so loading remains strict and no parameter is left at
    # random initialization.
    named_parameters = dict(core.named_parameters(remove_duplicate=False))
    canonical_prefix = "head.scratch.output_conv2_aux.0.2"
    for level in range(1, 4):
        for suffix in ("weight", "bias"):
            canonical = f"{canonical_prefix}.{suffix}"
            alias = f"head.scratch.output_conv2_aux.{level}.2.{suffix}"
            if canonical not in state or alias not in expected:
                raise RuntimeError(f"DA3 shared LayerNorm topology mismatch: {alias}")
            if named_parameters.get(alias) is not named_parameters.get(canonical):
                raise RuntimeError(f"DA3 expected a shared LayerNorm parameter: {alias}")
            state.setdefault(alias, state[canonical])

    core.load_state_dict(state, strict=True)
    return core


class DA3Backbone(DepthBackbone):
    name = "Da3"
    patch_size = 14

    def __init__(self, ckpt_path: str) -> None:
        super().__init__()
        self.core = _load_da3_anyview(ckpt_path).eval()
        self.core.requires_grad_(False)
        self.feat_dim = self._infer_feat_dim()

    def _infer_feat_dim(self) -> int:
        gs_head = getattr(self.core, "gs_head", None)
        projects = getattr(gs_head, "projects", None)
        if projects is not None and len(projects) > 0 and hasattr(projects[0], "in_channels"):
            return int(projects[0].in_channels)
        head = getattr(self.core, "head", None)
        norm = getattr(head, "norm", None)
        if norm is not None and hasattr(norm, "normalized_shape"):
            return int(norm.normalized_shape[0])
        return 1024

    @torch.no_grad()
    def forward_views(self, views_rgb: torch.Tensor) -> BackboneOutput:
        output, feats = self.core.forward_no_gs_with_feats(
            views_rgb,
            extrinsics=None,
            intrinsics=None,
            export_feat_layers=[],
            use_ray_pose=False,
            ref_view_strategy="saddle_balanced",
            align_to_gt=False,
            target_view_mask=None,
            apply_target_view_attn_mask=None,
            source_target_attention_impl="split_sdpa",
        )
        return BackboneOutput(
            x=views_rgb,
            feats=feats,
            depth0=output.depth,
            extrinsics0=output.extrinsics,
            intrinsics0=output.intrinsics,
        )

    def make_depth_head(self):
        head = getattr(self.core, "head", None)
        if head is None:
            raise ValueError("DA3 depth head is required for NVS d1 initialization.")
        return deepcopy(head)
