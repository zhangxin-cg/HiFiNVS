"""Load and verify HiFiNVS checkpoints."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from ..inference.reconstruction import Reconstructor
from ..models.model import InferenceCore
from .config import build_model_config
from .io import sha256_file
from .registry import ModelSpec, get_model_spec


def _require_weight(root: Path, filename: str, size: int, sha256: str) -> Path:
    path = root / filename
    if not path.is_file() or path.stat().st_size != size or sha256_file(path) != sha256:
        raise RuntimeError(f"Missing or corrupt checkpoint: {path}")
    return path


def _summarize_nvs_state(state: dict) -> dict:
    invalid = [key for key in state if not key.startswith("nvs_head.")]
    if invalid:
        raise RuntimeError(f"NVS file contains non-head tensors: {invalid[:8]}")
    non_fp32 = [
        f"{key}:{tensor.dtype}"
        for key, tensor in state.items()
        if tensor.is_floating_point() and str(tensor.dtype) != "torch.float32"
    ]
    if non_fp32:
        raise RuntimeError(f"NVS floating tensors must be FP32: {non_fp32[:8]}")
    schema = [
        {
            "key": key,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
        }
        for key, tensor in sorted(state.items())
    ]
    encoded = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return {
        "tensor_count": len(state),
        "architecture_fingerprint": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
    }


def _validate_camera_config(config: dict, spec: ModelSpec) -> None:
    frontend = (config.get("sample_frontends") or {}).get("v1_sample") or {}
    router = config.get("evidence_router") or {}
    actual = {
        "image_feature_encoder": config.get("image_feature_encoder"),
        "sample_frontend": config.get("sample_frontend"),
        "use_error_evidence": config.get("use_error_evidence"),
        "use_rendering_feedback": config.get("use_rendering_feedback", True),
        "subgrid": frontend.get("subgrid"),
        "slot_dim": frontend.get("slot_dim"),
        "dim": config.get("dim"),
        "pe_dim": config.get("pe_dim"),
        "num_heads": config.get("num_heads"),
        "cross_layers": config.get("cross_layers"),
        "self_layers": config.get("self_layers"),
        "camera_query_layers": config.get("camera_query_layers"),
        "router": router.get("version"),
        "max_observation_views": router.get("max_observation_views"),
        "min_coverage": config.get("min_coverage"),
        "depth_rel_thresh": config.get("depth_rel_thresh"),
        "max_rot_deg": config.get("max_rot_deg"),
        "max_trans_rel": config.get("max_trans_rel"),
        "refine_intrinsics_enable": config.get("refine_intrinsics_enable"),
        "max_focal_log": config.get("max_focal_log"),
        "max_principal_norm": config.get("max_principal_norm"),
        "query_chunk": config.get("query_chunk"),
        "evidence_chunk": config.get("evidence_chunk"),
        "cross_attn_chunk": config.get("cross_attn_chunk"),
        "high_dim_dtype": config.get("high_dim_dtype"),
    }
    expected = {
        **actual,
        "image_feature_encoder": "resnet18_shared_multilevel",
        "sample_frontend": "v1_sample",
        "use_error_evidence": True,
        "use_rendering_feedback": True,
        "subgrid": 7,
        "slot_dim": 64,
        "dim": 256,
        "pe_dim": 64,
        "num_heads": 8,
        "cross_layers": 2,
        "self_layers": 2,
        "camera_query_layers": 2,
        "router": "view_grouped_v1",
        "max_observation_views": 12,
        "min_coverage": 0.1,
        "depth_rel_thresh": 0.1,
        "max_rot_deg": 10.0,
        "max_trans_rel": 0.1,
        "refine_intrinsics_enable": True,
        "max_focal_log": 0.15,
        "max_principal_norm": 0.04,
        "query_chunk": 512,
        "evidence_chunk": 512,
        "cross_attn_chunk": 2048 if spec.model_id == "da3_960p" else 8192,
        "high_dim_dtype": "bf16",
    }
    if actual != expected:
        differing = sorted(key for key in actual if actual[key] != expected[key])
        raise RuntimeError(f"Camera Refiner config mismatch for {spec.model_id}: {differing}")


def _load_camera_refiner(core, checkpoint: Path, resnet_checkpoint: Path, spec: ModelSpec) -> None:
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload.get("format") != "source_camera_updater_state_v1":
        raise RuntimeError(f"Unsupported Camera Refiner checkpoint: {checkpoint}")
    state = payload.get("state_dict")
    updater_config = payload.get("model_source_camera_updater_cfg")
    if not isinstance(state, dict) or not isinstance(updater_config, dict):
        raise RuntimeError(f"Incomplete Camera Refiner checkpoint: {checkpoint}")
    updater_config = deepcopy(updater_config)
    _validate_camera_config(updater_config, spec)
    updater_config["image_feature_ckpt_path"] = str(resnet_checkpoint)
    core.source_camera_updater_cfg = updater_config
    core.source_camera_updater = core.build_camera_refiner().eval()
    frozen_image = {
        key: value
        for key, value in core.source_camera_updater.state_dict().items()
        if key.startswith("image_feature.")
    }
    checkpoint_image_keys = {key for key in state if key.startswith("image_feature.")}
    if checkpoint_image_keys and checkpoint_image_keys != set(frozen_image):
        raise RuntimeError("Camera Refiner contains a partial frozen image encoder")
    if not checkpoint_image_keys:
        state = {**state, **frozen_image}
    core.source_camera_updater.load_state_dict(state, strict=True)


def _load_nvs_head(core: InferenceCore, state: dict) -> None:
    owned = {
        key.removeprefix("nvs_head."): value
        for key, value in state.items()
        if key.startswith("nvs_head.")
    }
    expected = core.nvs_head.state_dict()
    missing = sorted(set(expected) - set(owned))
    unexpected = sorted(set(owned) - set(expected))
    mismatch = sorted(
        key
        for key in set(expected) & set(owned)
        if tuple(expected[key].shape) != tuple(owned[key].shape)
    )
    if missing or unexpected or mismatch:
        raise RuntimeError(
            f"NVS topology mismatch: missing={missing[:8]} unexpected={unexpected[:8]} "
            f"shape_mismatch={mismatch[:8]}"
        )
    core.nvs_head.load_state_dict(owned, strict=True)


def load_model(
    model_id: str,
    *,
    weights: str | Path,
    backbone_checkpoint: str | Path,
    resnet_checkpoint: str | Path,
    device: str = "cuda:0",
) -> Reconstructor:
    """Load the NVS head and its matching Camera Refiner."""
    import torch
    from safetensors.torch import load_file

    spec: ModelSpec = get_model_spec(model_id)
    weight_root = Path(weights).expanduser().resolve()
    nvs_path = _require_weight(weight_root, spec.nvs_file, spec.nvs_bytes, spec.nvs_sha256)
    camera_path = _require_weight(
        weight_root, spec.camera_file, spec.camera_bytes, spec.camera_sha256
    )
    config = build_model_config(
        spec,
        Path(backbone_checkpoint).expanduser().resolve(),
    )
    core = InferenceCore(config)
    state = load_file(str(nvs_path), device="cpu")
    summary = _summarize_nvs_state(state)
    if (
        summary["tensor_count"] != spec.nvs_tensors
        or summary["architecture_fingerprint"] != spec.architecture
    ):
        raise RuntimeError(f"NVS architecture identity mismatch: {model_id}")
    _load_nvs_head(core, state)
    _load_camera_refiner(
        core,
        camera_path,
        Path(resnet_checkpoint).expanduser().resolve(),
        spec,
    )
    core.to(torch.device(device)).eval().requires_grad_(False)
    return Reconstructor(core, model_id=model_id, device=device)
