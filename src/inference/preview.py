"""Media exports from the final Gaussian scene and its refined source cameras."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline
from torch.nn.functional import interpolate

from .images import PreparedImages, rgb_uint8
from .reconstruction import Reconstruction, Reconstructor

VIDEO_FPS = 30
VIDEO_FRAMES = 5 * VIDEO_FPS
RENDER_BATCH = 8

# A single near-bright inverse-depth scale shared by the source views.
DEPTH_PALETTE = np.array(
    [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
    dtype=np.uint8,
)


def _trajectory(source_w2c: torch.Tensor) -> torch.Tensor:
    w2c = source_w2c[0].detach().cpu().double().numpy()
    if len(w2c) < 2 or not np.isfinite(w2c).all():
        raise ValueError("The trajectory requires at least two valid refined cameras.")
    try:
        c2w = np.linalg.inv(w2c)
    except np.linalg.LinAlgError as exc:
        raise ValueError("A refined camera is singular; cannot interpolate a trajectory.") from exc

    keyframes = np.linspace(0.0, 1.0, len(c2w))
    t = np.linspace(0.0, 1.0, VIDEO_FRAMES)
    t = t * t * (3.0 - 2.0 * t)

    poses = np.broadcast_to(np.eye(4), (VIDEO_FRAMES, 4, 4)).copy()
    poses[:, :3, 3] = PchipInterpolator(keyframes, c2w[:, :3, 3], axis=0)(t)
    rotations = Rotation.from_matrix(c2w[:, :3, :3])
    poses[:, :3, :3] = RotationSpline(keyframes, rotations)(t).as_matrix()
    interpolated = np.linalg.inv(poses)
    interpolated[[0, -1]] = w2c[[0, -1]]
    return torch.as_tensor(
        interpolated[None], dtype=source_w2c.dtype, device=source_w2c.device
    )


def _save_source_panels(
    output: Path,
    prepared: PreparedImages,
    rgb: torch.Tensor,
    refined_depth: torch.Tensor,
) -> None:
    output.mkdir()
    rendered = rgb_uint8(rgb[0])
    width, height = prepared.output_size
    depths = interpolate(
        refined_depth.float(), (height, width), mode="bilinear", align_corners=False
    )[0].cpu().numpy()
    mask = np.isfinite(depths) & (depths > 0)
    inverse_depth = np.reciprocal(depths[mask].astype(np.float64))
    low, high = np.percentile(inverse_depth, (2, 98)) if inverse_depth.size else (0.0, 0.0)
    levels = np.linspace(0.0, 1.0, len(DEPTH_PALETTE))

    for index, path in enumerate(prepared.source_files):
        with Image.open(path) as image:
            source = np.asarray(
                image.convert("RGB").resize(prepared.output_size, Image.Resampling.LANCZOS)
            )
        valid = mask[index]
        values = np.reciprocal(depths[index][valid].astype(np.float64))
        scaled = np.full(values.shape, 0.5)
        if high > low:
            scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
        colored = np.zeros_like(rendered[index])
        colored[valid] = np.stack(
            [np.interp(scaled, levels, channel) for channel in DEPTH_PALETTE.T], axis=-1
        ).round().astype(np.uint8)
        panel = np.concatenate((source, rendered[index], colored), axis=1)
        Image.fromarray(panel).save(output / f"{index:03d}.png")


def save_preview(
    output: Path,
    prepared: PreparedImages,
    pipeline: Reconstructor,
    reconstruction: Reconstruction,
    rgb: torch.Tensor,
    refined_depth: torch.Tensor,
    *,
    ffmpeg: str,
) -> None:
    _save_source_panels(output / "source_views", prepared, rgb, refined_depth)
    w2c = _trajectory(reconstruction.source_w2c)
    # The Camera Refiner predicts a single shared intrinsic matrix.
    intrinsics = reconstruction.source_intrinsics[:, :1].expand(-1, VIDEO_FRAMES, -1, -1)
    width, height = prepared.output_size
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(VIDEO_FPS), "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-threads", "4", "-movflags", "+faststart", str(output / "trajectory.mp4"),
    ]
    print(f"[trajectory-start] {VIDEO_FRAMES} frames at {VIDEO_FPS} fps", flush=True)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for start in range(0, VIDEO_FRAMES, RENDER_BATCH):
            end = start + RENDER_BATCH
            frames, _ = pipeline.render(
                reconstruction, w2c[:, start:end], intrinsics[:, start:end],
                output_size=prepared.output_size, mode="RGB",
            )
            encoder.stdin.write(rgb_uint8(frames[0]).tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg failed to encode trajectory.mp4.")
    print("[trajectory-complete] trajectory.mp4", flush=True)
