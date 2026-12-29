"""Prepare source images for inference."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from ..weights.registry import get_model_spec

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def _filename_order(path: Path) -> tuple:
    name = path.name.casefold()
    parts = tuple(
        int(part) if index % 2 else part
        for index, part in enumerate(re.split(r"([0-9]+)", name))
    )
    return parts, name, path.name


def folder_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise ValueError(f"Image folder does not exist or is not a directory: {folder}")
    images = sorted(
        (
            path for path in folder.iterdir()
            if not path.name.startswith(".")
            and path.suffix.lower() in IMAGE_SUFFIXES
            and path.is_file()
        ),
        key=_filename_order,
    )
    if not images:
        supported = ", ".join(IMAGE_SUFFIXES)
        raise ValueError(f"No supported images in {folder}. Expected: {supported}")
    return images


@dataclass(frozen=True)
class PreparedImages:
    rgb: torch.Tensor
    source_files: tuple[Path, ...]
    inference_size: tuple[int, int]
    output_size: tuple[int, int]


def rgb_uint8(rgb: torch.Tensor) -> np.ndarray:
    """Convert a batch of RGB images from VCHW to VHWC for image/video output."""
    return (
        (rgb.detach().float().clamp(0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy() * 255.0)
        .round()
        .astype(np.uint8)
    )


def inference_size(output_size: tuple[int, int], patch_size: int = 14) -> tuple[int, int]:
    width, height = output_size
    return (
        max(patch_size, width // patch_size * patch_size),
        max(patch_size, height // patch_size * patch_size),
    )


def prepare_images(paths: Sequence[str | Path], model_id: str) -> PreparedImages:
    """Resize source RGB using DL3DV preprocessing."""
    files = tuple(Path(path).expanduser().resolve() for path in paths)
    if not files:
        raise ValueError("At least one source image is required")
    spec = get_model_spec(model_id)
    infer_wh = inference_size(spec.resolution)
    tensors = []
    for path in files:
        try:
            with Image.open(path) as image:
                resized = image.convert("RGB").resize(infer_wh, Image.Resampling.LANCZOS)
                array = np.asarray(resized, dtype=np.float32) / 255.0
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Cannot read image {path}: {exc}") from exc
        tensors.append(torch.from_numpy(array).permute(2, 0, 1).contiguous())
    return PreparedImages(
        rgb=torch.stack(tensors),
        source_files=files,
        inference_size=infer_wh,
        output_size=spec.resolution,
    )
