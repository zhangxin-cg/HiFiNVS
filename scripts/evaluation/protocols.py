"""Fixed DL3DV protocols; only model, view count and camera setting vary."""

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODES = ("gt", "before", "after")


def protocol(model, views, resolution, source_id):
    from hifinvs.weights.registry import get_model_spec

    spec = get_model_spec(model)
    if resolution not in ((960,) if model == "da3_960p" else (448, 480)):
        raise ValueError(f"{model} does not support the {resolution}p protocol")
    path = ROOT / "manifests" / f"dl3dv_{views}v.json"
    samples = json.loads(path.read_text())["samples"]
    if len(samples) != 140 or any(
        len(s["source"]) != views or len(s["target"]) != 8 for s in samples
    ):
        raise ValueError(f"Invalid DL3DV manifest: {path}")
    final = (448, 256) if resolution == 448 else (resolution, resolution * 9 // 16)
    record = {
        "model": model,
        "source_views": views,
        "target_views": 8,
        "source_id": source_id,
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "nvs_sha256": spec.nvs_sha256,
        "camera_sha256": spec.camera_sha256,
        "metric_wh": list(final),
        "infer_wh": [n // 14 * 14 for n in final],
        "preprocess_policy": "resize_then_center_crop_480x270_to_448x256"
        if resolution == 448
        else f"resize_exact_{final[0]}x{final[1]}",
        "dataset": "hwjiang/DL3DV-benchmark-preprocessed",
        "dataset_revision": "9d040c887f89aada56213476087bb6688d880b0a",
        "gt": "source-only Sim3 GT source/target cameras and K; no EPA",
        "before": "backbone source cameras and shared K; initial source-only Sim3 target seed; MatchBA2/EPA100",
        "after": "one source-camera refinement step; initial source-only Sim3 target seed; refined shared K; MatchBA2/EPA100",
        "target_optimization": "8 target poses jointly; lr_rot=lr_trans=1e-4; MSE; fixed Gaussians and K",
    }
    return samples, record


def source_identity():
    """Identify the installed runtime and the evaluation scripts actually used."""
    directories = [("scripts/evaluation", ROOT / "scripts/evaluation")]
    for package, prefix in (
        ("hifinvs", "src"),
        ("depth_anything_3", "third_party/depth_anything_3"),
        ("pi3", "third_party/pi3"),
        ("vggt", "third_party/vggt"),
        ("hifinvs_xfeat", "third_party/xfeat"),
    ):
        spec = importlib.util.find_spec(package)
        locations = list(spec.submodule_search_locations or ()) if spec else []
        if len(locations) != 1:
            raise RuntimeError(f"Install this release in a clean environment: {package}")
        directories.append((prefix, Path(locations[0])))
    value = hashlib.sha256()
    for prefix, directory in sorted(directories):
        for path in sorted(directory.rglob("*.py")):
            value.update(f"{prefix}/{path.relative_to(directory).as_posix()}".encode())
            value.update(path.read_bytes())
        if prefix == "src":
            value.update((directory / "weights/backbone_assets.json").read_bytes())
    return value.hexdigest()
