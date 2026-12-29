"""Reconstruct and render a scene from unposed images with camera refinement."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from ..weights.assets import MANIFEST
from ..weights.io import sha256_file, write_json
from ..weights.loader import load_model
from ..weights.registry import MODEL_SPECS
from .images import folder_images, prepare_images, rgb_uint8


def _query_cameras(
    path: Path | None,
    reconstruction,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if path is None:
        return reconstruction.source_w2c, reconstruction.source_intrinsics
    with np.load(path) as data:
        w2c = torch.from_numpy(np.asarray(data["w2c"], dtype=np.float32))
        intrinsics = torch.from_numpy(np.asarray(data["intrinsics"], dtype=np.float32))
    if w2c.ndim == 3:
        w2c = w2c.unsqueeze(0)
    if intrinsics.ndim == 3:
        intrinsics = intrinsics.unsqueeze(0)
    return w2c.to(device), intrinsics.to(device)


def _save_rgb(rgb: torch.Tensor, output: Path) -> None:
    for index, image in enumerate(rgb_uint8(rgb[0])):
        Image.fromarray(image).save(output / f"render_{index:03d}.png")


def _default_checkpoint(backbones: Path, name: str) -> Path:
    asset = json.loads(MANIFEST.read_text(encoding="utf-8"))["assets"][name]
    directory = backbones / asset["directory"]
    files = [directory / record["name"] for record in asset["files"]]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {name} checkpoint file: {path}. "
                "See Model weights in README.md for the download link."
            )
    return directory if name == "da3" else files[0]


@contextmanager
def _output_directory(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as temporary:
        directory = Path(temporary)
        yield directory
        directory.rename(path)


def _save_results(output, args, prepared, pipeline, reconstruction, rgb, depth) -> None:
    _save_rgb(rgb, output)
    np.savez_compressed(
        output / "reconstruction.npz",
        source_w2c=reconstruction.source_w2c.detach().cpu().numpy(),
        source_intrinsics=reconstruction.source_intrinsics.detach().cpu().numpy(),
        render_depth=depth.detach().float().cpu().numpy(),
        source_files=np.asarray([path.name for path in prepared.source_files]),
        inference_size=np.asarray(prepared.inference_size),
        output_size=np.asarray(prepared.output_size),
    )
    spec = MODEL_SPECS[args.model_id]
    run = {
        "format": "hifinvs_inference_run_v1",
        "model_id": args.model_id,
        "release_weights": {
            "nvs": {"file": spec.nvs_file, "sha256": spec.nvs_sha256},
            "camera_refiner": {
                "file": spec.camera_file,
                "sha256": spec.camera_sha256,
            },
        },
        "backbone_checkpoint": args.backbone_checkpoint.name,
        "resnet_checkpoint": args.resnet_checkpoint.name,
        "source_files": [
            {"path": path.name, "sha256": sha256_file(path)} for path in prepared.source_files
        ],
        "source_rgb_sha256": hashlib.sha256(
            prepared.rgb.contiguous().numpy().tobytes()
        ).hexdigest(),
        "query_file": None if args.queries is None else args.queries.name,
        "query_sha256": None
        if args.queries is None
        else sha256_file(args.queries.expanduser().resolve()),
        "inference_size_wh": list(prepared.inference_size),
        "output_size_wh": list(prepared.output_size),
        "render_count": int(rgb.shape[1]),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": str(pipeline.device),
            "gpu": (
                torch.cuda.get_device_name(pipeline.device)
                if pipeline.device.type == "cuda"
                else None
            ),
        },
    }
    write_json(output / "run.json", run)


def _run(args) -> None:
    folder = args.image_dir is not None
    preview = folder and args.queries is None
    if folder:
        args.image_dir = args.image_dir.expanduser().resolve()
        args.images = folder_images(args.image_dir)
        args.output = args.output or Path("results", "custom", args.image_dir.name, args.model_id)
    args.output = args.output.expanduser().resolve()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise ValueError(f"Output path already in use: {args.output}. Choose a new --output.")

    spec = MODEL_SPECS[args.model_id]
    print(
        f"[inference-start] {args.model_id}, {len(args.images)} images, "
        f"{spec.resolution[0]}x{spec.resolution[1]}, Camera Refiner enabled",
        flush=True,
    )
    prepared = prepare_images(args.images, args.model_id)
    if preview:
        if len(prepared.source_files) < 2:
            raise ValueError("Provide at least two images to render a trajectory.")
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Video export requires imageio-ffmpeg. Install requirements.txt."
            ) from exc

        from .preview import save_preview

        ffmpeg = get_ffmpeg_exe()

    backbones = Path(os.environ.get("BACKBONES_ROOT", "backbones")).expanduser()
    args.backbone_checkpoint = args.backbone_checkpoint or _default_checkpoint(backbones, spec.backbone)
    args.resnet_checkpoint = args.resnet_checkpoint or _default_checkpoint(backbones, "resnet18")
    pipeline = load_model(
        args.model_id,
        weights=args.weights or Path(os.environ.get("OURS_WEIGHTS", "weights")),
        backbone_checkpoint=args.backbone_checkpoint,
        resnet_checkpoint=args.resnet_checkpoint,
        device=args.device,
    )
    if preview:
        encoding = pipeline.encode(prepared.rgb)
        reconstruction = pipeline.reconstruct_unposed(encoding)
        refined_depth = encoding.depth_context.depth_stage1
        del encoding
    else:
        reconstruction = pipeline.reconstruct(prepared.rgb)
    w2c, intrinsics = _query_cameras(args.queries, reconstruction, pipeline.device)
    rgb, render_depth = pipeline.render(
        reconstruction, w2c, intrinsics,
        output_size=prepared.output_size, mode="RGB" if preview else "RGB+ED",
    )
    with _output_directory(args.output) as output:
        if preview:
            save_preview(output, prepared, pipeline, reconstruction, rgb, refined_depth, ffmpeg=ffmpeg)
        else:
            _save_results(output, args, prepared, pipeline, reconstruction, rgb, render_depth)
    if preview:
        print(f"[complete] {args.output}: trajectory.mp4 and {rgb.shape[1]} source-view panels")
        return
    print(
        f"[complete] {args.model_id}: {len(prepared.source_files)} source images -> "
        f"{rgb.shape[1]} renders in {args.output}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image_dir", type=Path, help="Image folder for a trajectory and source-view panels")
    inputs.add_argument("--images", type=Path, nargs="+", help="Explicit image paths in source order")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model_id", choices=tuple(MODEL_SPECS))
    model.add_argument("--resolution", type=int, choices=(480, 960), help="DA3 preset (default: 960)")
    parser.add_argument(
        "--weights", type=Path, help="HiFiNVS weights (default: OURS_WEIGHTS or weights/)"
    )
    parser.add_argument("--backbone_checkpoint", type=Path)
    parser.add_argument("--resnet_checkpoint", type=Path)
    parser.add_argument(
        "--queries", type=Path,
        help="Optional NPZ with w2c and pixel intrinsics at the inference resolution. "
             "Use the reconstructed scene's coordinate system and scale.",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Output folder (default with --image_dir: results/custom/<scene>/<model>)",
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.images is not None and args.output is None:
        parser.error("--output is required with --images")
    args.model_id = args.model_id or f"da3_{args.resolution or 960}p"
    try:
        _run(args)
    except torch.cuda.OutOfMemoryError:
        parser.exit(1, "[error] CUDA ran out of memory. Try fewer images or the 480p preset.\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"[error] {exc}\n")


if __name__ == "__main__":
    main()
