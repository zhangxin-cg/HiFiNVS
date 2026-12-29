"""DL3DV image and pixel-intrinsic transforms for evaluation."""

import numpy as np
import torch
from PIL import Image

from .crop import resize_then_center_crop


def prepare_image(image, intrinsics, resolution):
    final_wh = (448, 256) if resolution == 448 else (resolution, resolution * 9 // 16)
    infer_wh = tuple(n // 14 * 14 for n in final_wh)
    k = np.asarray(intrinsics, dtype=np.float32).copy()
    if resolution == 448:
        image, k, _ = resize_then_center_crop(
            image,
            k,
            resize_wh=(480, 270),
            target_wh=(448, 256),
            policy="resize_then_center_crop_480x270_to_448x256",
        )
    # For 480/960, resize directly from the original image to each canvas.
    # Resizing through the metric canvas would change the network input pixels.
    infer_image = image.resize(infer_wh, Image.Resampling.LANCZOS)
    final_image = image.resize(final_wh, Image.Resampling.LANCZOS)
    k[0, :] *= float(infer_wh[0]) / image.width
    k[1, :] *= float(infer_wh[1]) / image.height
    rgb = (
        torch.from_numpy(np.asarray(infer_image, dtype=np.float32) / 255)
        .permute(2, 0, 1)
        .contiguous()
    )
    truth = np.asarray(final_image, dtype=np.uint8)
    return rgb, truth, k
