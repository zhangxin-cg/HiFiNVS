"""Pixel-intrinsic rendering shared by inference and target-pose evaluation."""

from typing import Any

import torch
from depth_anything_3.utils.geometry import as_homogeneous

from .gsplat_backend import render_rgb_depth


def render_views(
    gaussians: Any,
    cameras: torch.Tensor,
    intrinsics: torch.Tensor,
    output_h: int,
    output_w: int,
    intrinsics_h: int | None = None,
    intrinsics_w: int | None = None,
    color_sh_degree: int = 1,
    mode: str = "RGB+ED",
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, views = int(cameras.shape[0]), int(cameras.shape[1])
    extr = as_homogeneous(cameras).reshape(-1, 4, 4).float()
    intr = intrinsics.reshape(-1, 3, 3).float().clone()
    intr[..., 0, :] /= float(intrinsics_w or output_w)
    intr[..., 1, :] /= float(intrinsics_h or output_h)
    rgb, depth = render_rgb_depth(
        extrinsics=extr,
        intrinsics=intr,
        image_shape=(output_h, output_w),
        gaussians=gaussians,
        views_per_scene=views,
        color_sh_degree=color_sh_degree,
        render_mode=mode,
    )
    return rgb.reshape(batch, views, *rgb.shape[1:]), (
        None if depth is None else depth.reshape(batch, views, *depth.shape[1:])
    )


def render_feedback(
    gaussians: Any,
    cameras: torch.Tensor,
    intrinsics: torch.Tensor,
    h: int,
    w: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match the verified Camera Refiner path: one source view per render call."""
    rgbs, depths = [], []
    for view in range(int(cameras.shape[1])):
        rgb, depth = render_views(
            gaussians,
            cameras[:, view : view + 1],
            intrinsics[:, view : view + 1],
            h,
            w,
        )
        rgbs.append(rgb)
        depths.append(depth)
    return torch.cat(rgbs, dim=1), torch.cat(depths, dim=1)
