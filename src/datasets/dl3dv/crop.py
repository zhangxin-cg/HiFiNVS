from dataclasses import dataclass

import numpy as np
from PIL import Image

LANCZOS = Image.Resampling.LANCZOS


@dataclass(frozen=True)
class PreprocessMeta:
    source_wh: tuple[int, int]
    final_wh: tuple[int, int]
    scale_xy: tuple[float, float]
    crop_xy: tuple[float, float]
    policy: str


def resize_then_center_crop(
    image: Image.Image,
    intrinsics: np.ndarray | None,
    resize_wh: tuple[int, int],
    target_wh: tuple[int, int],
    *,
    policy: str,
) -> tuple[Image.Image, np.ndarray | None, PreprocessMeta]:
    """Resize to a fixed intermediate canvas, then center-crop with exact K updates."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.convert("RGB")
    src_w, src_h = image.size
    resize_w, resize_h = (int(resize_wh[0]), int(resize_wh[1]))
    target_w, target_h = (int(target_wh[0]), int(target_wh[1]))
    if target_w > resize_w or target_h > resize_h:
        raise ValueError(f"{policy} cannot crop {(resize_w, resize_h)} to {(target_w, target_h)}")

    if (src_w, src_h) != (resize_w, resize_h):
        image = image.resize((resize_w, resize_h), LANCZOS)
    crop_x = (resize_w - target_w) // 2
    crop_y = (resize_h - target_h) // 2
    image = image.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))

    sx = float(resize_w) / float(src_w)
    sy = float(resize_h) / float(src_h)
    intrinsics_out = None
    if intrinsics is not None:
        intrinsics_out = np.asarray(intrinsics, dtype=np.float32).copy()
        intrinsics_out[0, :] *= sx
        intrinsics_out[1, :] *= sy
        intrinsics_out[0, 2] -= float(crop_x)
        intrinsics_out[1, 2] -= float(crop_y)

    meta = PreprocessMeta(
        source_wh=(src_w, src_h),
        final_wh=(target_w, target_h),
        scale_xy=(sx, sy),
        crop_xy=(float(crop_x), float(crop_y)),
        policy=str(policy),
    )
    return image, intrinsics_out, meta
