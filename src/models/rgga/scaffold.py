from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from depth_anything_3.utils.geometry import affine_inverse

from ...geometry.rays import compact_world_rays as get_world_rays


@dataclass
class PatchSubpointScaffold:
    points: torch.Tensor
    depth: torch.Tensor
    valid: torch.Tensor
    normals: torch.Tensor
    normal_valid: torch.Tensor
    ph: int
    pw: int
    subgrid: int
    crop_h: int
    crop_w: int


def avg_pool_subpatch_map(
    x: torch.Tensor,
    patch_size: int,
    subgrid: int,
    crop_h: int,
    crop_w: int,
) -> torch.Tensor:
    if patch_size % subgrid != 0:
        raise ValueError(f"patch_size={patch_size} must be divisible by subgrid={subgrid}")
    b, s, _, _ = x.shape
    cell = patch_size // subgrid
    ph, pw = crop_h // patch_size, crop_w // patch_size
    x_crop = x[:, :, :crop_h, :crop_w].reshape(b * s, 1, crop_h, crop_w)
    y = F.avg_pool2d(x_crop, kernel_size=cell, stride=cell)
    y = y.reshape(b, s, ph, subgrid, pw, subgrid)
    y = y.permute(0, 1, 2, 4, 3, 5).contiguous()
    return y.reshape(b, s, ph, pw, subgrid * subgrid)


def _oriented_grid_normals(
    points_grid: torch.Tensor,
    valid_grid: torch.Tensor,
    c2w: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    normals = torch.zeros_like(points_grid)
    normal_valid = torch.zeros_like(valid_grid, dtype=torch.bool)
    if points_grid.shape[2] < 3 or points_grid.shape[3] < 3:
        return normals, normal_valid

    center = points_grid[:, :, 1:-1, 1:-1]
    left = points_grid[:, :, 1:-1, :-2]
    right = points_grid[:, :, 1:-1, 2:]
    up = points_grid[:, :, :-2, 1:-1]
    down = points_grid[:, :, 2:, 1:-1]
    dx = right - left
    dy = down - up
    n = torch.cross(dx, dy, dim=-1)
    n_norm = torch.linalg.norm(n, dim=-1, keepdim=True)
    finite = torch.isfinite(n).all(dim=-1) & torch.isfinite(n_norm[..., 0])
    valid = (
        valid_grid[:, :, 1:-1, 1:-1]
        & valid_grid[:, :, 1:-1, :-2]
        & valid_grid[:, :, 1:-1, 2:]
        & valid_grid[:, :, :-2, 1:-1]
        & valid_grid[:, :, 2:, 1:-1]
        & finite
        & (n_norm[..., 0] > eps)
    )
    n = n / n_norm.clamp_min(eps)

    cam_center = c2w[..., :3, 3].view(c2w.shape[0], c2w.shape[1], 1, 1, 3)
    to_cam = cam_center - center
    facing = (n * to_cam).sum(dim=-1, keepdim=True) >= 0
    n = torch.where(facing, n, -n)
    n = torch.where(valid.unsqueeze(-1), n, torch.zeros_like(n))

    normals[:, :, 1:-1, 1:-1] = n
    normal_valid[:, :, 1:-1, 1:-1] = valid
    return normals, normal_valid


def build_patch_subpoint_scaffold(
    depth: torch.Tensor,
    extrinsics_w2c: torch.Tensor,
    intrinsics: torch.Tensor,
    image_h: int,
    image_w: int,
    patch_size: int,
    subgrid: int = 7,
    crop_h: int | None = None,
    crop_w: int | None = None,
) -> PatchSubpointScaffold:
    b, s, _, _ = depth.shape
    subgrid = int(max(1, subgrid))
    if patch_size % subgrid != 0:
        raise ValueError(f"patch_size={patch_size} must be divisible by subgrid={subgrid}")
    crop_h = int(crop_h) if crop_h is not None else (image_h // patch_size) * patch_size
    crop_w = int(crop_w) if crop_w is not None else (image_w // patch_size) * patch_size
    ph, pw = crop_h // patch_size, crop_w // patch_size
    m = subgrid * subgrid
    depth_map = avg_pool_subpatch_map(
        depth,
        patch_size=patch_size,
        subgrid=subgrid,
        crop_h=crop_h,
        crop_w=crop_w,
    )

    row = torch.arange(ph, device=depth.device, dtype=depth.dtype).view(ph, 1, 1, 1)
    col = torch.arange(pw, device=depth.device, dtype=depth.dtype).view(1, pw, 1, 1)
    sub_y = torch.arange(subgrid, device=depth.device, dtype=depth.dtype).view(1, 1, subgrid, 1)
    sub_x = torch.arange(subgrid, device=depth.device, dtype=depth.dtype).view(1, 1, 1, subgrid)
    cell = float(patch_size) / float(subgrid)
    y = (row * float(patch_size) + (sub_y + 0.5) * cell) / float(image_h)
    x = (col * float(patch_size) + (sub_x + 0.5) * cell) / float(image_w)
    xy = torch.stack(
        [x.expand(ph, pw, subgrid, subgrid), y.expand(ph, pw, subgrid, subgrid)], dim=-1
    )
    xy = xy.reshape(1, 1, ph, pw, m, 2).expand(b, s, ph, pw, m, 2)

    intr_norm = intrinsics.clone()
    intr_row_scale = intr_norm.new_tensor([float(image_w), float(image_h), 1.0]).view(1, 1, 3, 1)
    intr_norm = intr_norm / intr_row_scale

    c2w = affine_inverse(extrinsics_w2c)
    origins, dirs = get_world_rays(
        xy,
        c2w[:, :, None, None, None].expand(-1, -1, ph, pw, m, -1, -1),
        intr_norm[:, :, None, None, None].expand(-1, -1, ph, pw, m, -1, -1),
    )
    cam_forward_world = c2w[..., :3, 2][:, :, None, None, None, :].expand(-1, -1, ph, pw, m, -1)
    cos_theta = torch.abs((dirs * cam_forward_world).sum(dim=-1)).clamp_min(1e-6)
    depth_range = depth_map / cos_theta
    points = origins + dirs * depth_range[..., None]
    valid = torch.isfinite(points).all(dim=-1) & torch.isfinite(depth_range) & (depth_range > 1e-6)

    points_grid = points.reshape(b, s, ph, pw, subgrid, subgrid, 3)
    points_grid = points_grid.permute(0, 1, 2, 4, 3, 5, 6).reshape(
        b, s, ph * subgrid, pw * subgrid, 3
    )
    valid_grid = valid.reshape(b, s, ph, pw, subgrid, subgrid)
    valid_grid = valid_grid.permute(0, 1, 2, 4, 3, 5).reshape(b, s, ph * subgrid, pw * subgrid)
    normals_grid, normal_valid_grid = _oriented_grid_normals(points_grid, valid_grid, c2w)
    normals = normals_grid.reshape(b, s, ph, subgrid, pw, subgrid, 3)
    normals = normals.permute(0, 1, 2, 4, 3, 5, 6).reshape(b, s * ph * pw, m, 3)
    normal_valid = normal_valid_grid.reshape(b, s, ph, subgrid, pw, subgrid)
    normal_valid = normal_valid.permute(0, 1, 2, 4, 3, 5).reshape(b, s * ph * pw, m)

    return PatchSubpointScaffold(
        points=points.reshape(b, s * ph * pw, m, 3),
        depth=depth_range.reshape(b, s * ph * pw, m),
        valid=valid.reshape(b, s * ph * pw, m),
        normals=normals,
        normal_valid=normal_valid,
        ph=ph,
        pw=pw,
        subgrid=subgrid,
        crop_h=crop_h,
        crop_w=crop_w,
    )
