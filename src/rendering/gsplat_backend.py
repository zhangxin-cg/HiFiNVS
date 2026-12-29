from __future__ import annotations

import fcntl
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from einops import rearrange

from .spherical_harmonics import _opacity_for_view


@lru_cache(maxsize=1)
def _rasterizer():
    """Serialize gsplat's first CUDA build across processes using the same cache."""
    from torch.utils.cpp_extension import get_default_build_root

    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root())
    root.mkdir(parents=True, exist_ok=True)
    # gsplat recreates its build directory, so keep the lock outside it.
    with (root / "hifinvs_gsplat.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from gsplat import rasterization
        from gsplat.cuda import _backend

        if _backend._C is None:
            raise RuntimeError("gsplat requires a CUDA toolkit with nvcc")
        return rasterization


def render_rgb_depth(
    *,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    image_shape: tuple[int, int],
    gaussians: Any,
    views_per_scene: int,
    color_sh_degree: int,
    render_mode: str = "RGB+ED",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render RGB and optional expected depth with gsplat."""
    rasterization = _rasterizer()
    views_per_scene = int(views_per_scene)
    if views_per_scene <= 0 or int(extrinsics.shape[0]) % views_per_scene != 0:
        raise ValueError(
            f"Invalid flattened camera layout {tuple(extrinsics.shape)} for "
            f"views_per_scene={views_per_scene}"
        )
    height, width = int(image_shape[0]), int(image_shape[1])
    harmonics = gaussians.harmonics
    keep_color_coefficients = (int(color_sh_degree) + 1) ** 2
    if int(harmonics.shape[-1]) < keep_color_coefficients:
        raise ValueError(
            f"Color SH degree {color_sh_degree} needs {keep_color_coefficients} "
            f"coefficients, found {harmonics.shape[-1]}"
        )
    color_coefficients = rearrange(
        harmonics[..., :keep_color_coefficients].contiguous(),
        "b g rgb d -> b g d rgb",
    )
    opacity_coefficients = gaussians.opacities
    if opacity_coefficients.ndim != 4 or tuple(opacity_coefficients.shape[-2:]) != (
        9,
        1,
    ):
        raise ValueError(
            "HiFiNVS renderer requires Opacity-SH2 coefficients [B,G,9,1], "
            f"got {tuple(opacity_coefficients.shape)}"
        )

    pixel_intrinsics = intrinsics.float().clone()
    pixel_intrinsics = pixel_intrinsics * pixel_intrinsics.new_tensor(
        [float(width), float(height), 1.0]
    ).view(1, 3, 1)
    view_matrices = extrinsics.float()
    batch = int(extrinsics.shape[0]) // views_per_scene
    images: list[torch.Tensor] = []
    depths: list[torch.Tensor] = []
    for scene in range(batch):
        start = scene * views_per_scene
        end = start + views_per_scene
        scene_views = view_matrices[start:end]
        scene_intrinsics = pixel_intrinsics[start:end].to(gaussians.means)
        camera_centers = torch.linalg.inv(scene_views.contiguous())[:, :3, 3].to(gaussians.means)
        backgrounds = color_coefficients.new_zeros((views_per_scene, 3))
        for view in range(views_per_scene):
            opacity = _opacity_for_view(
                gaussians.means[scene],
                camera_centers[view],
                opacity_coefficients[scene],
            )
            rendered, _, _ = rasterization(
                means=gaussians.means[scene].float().contiguous(),
                quats=gaussians.rotations[scene].float().contiguous(),
                scales=gaussians.scales[scene].float().contiguous(),
                opacities=opacity.float().contiguous(),
                colors=color_coefficients[scene].float().contiguous(),
                viewmats=scene_views[view : view + 1].float().contiguous(),
                Ks=scene_intrinsics[view : view + 1].float().contiguous(),
                backgrounds=backgrounds[view : view + 1].float().contiguous(),
                render_mode=render_mode,
                width=width,
                height=height,
                packed=False,
                sh_degree=int(color_sh_degree),
            )
            images.append(rendered[0, ..., :3].permute(2, 0, 1))
            if render_mode == "RGB+ED":
                depths.append(rendered[0, ..., -1])
    return torch.stack(images), torch.stack(depths) if depths else None
