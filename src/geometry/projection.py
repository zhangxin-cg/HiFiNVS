from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ProjectedPoints:
    uv_px: torch.Tensor
    uv01: torch.Tensor
    z: torch.Tensor
    in_bounds: torch.Tensor
    patch: torch.Tensor
    slot: torch.Tensor


def project_points_to_views(
    points_world: torch.Tensor,
    target_w2c: torch.Tensor,
    target_intrinsics: torch.Tensor,
    *,
    image_h: int,
    image_w: int,
    crop_h: int | None = None,
    crop_w: int | None = None,
    ph: int,
    pw: int,
    slot_grid: int,
) -> ProjectedPoints:
    """Project world-space points to candidate target views with one pixel convention.

    `uv_px` is in pixel-center coordinates used for patch/bin assignment.
    `uv01` is the corresponding align_corners=False grid-sample coordinate:
    grid = uv01 * 2 - 1.
    """
    if points_world.ndim != 4:
        raise ValueError(f"Expected points_world [B,N,M,3], got {tuple(points_world.shape)}")
    if target_w2c.ndim != 4:
        raise ValueError(
            f"Expected target_w2c [B,T,4,4] or [B,T,3,4], got {tuple(target_w2c.shape)}"
        )
    if target_intrinsics.ndim != 4:
        raise ValueError(
            f"Expected target_intrinsics [B,T,3,3], got {tuple(target_intrinsics.shape)}"
        )
    b, n, m, _ = points_world.shape
    t = int(target_w2c.shape[1])
    eps = 1e-6
    crop_h = int(image_h if crop_h is None else crop_h)
    crop_w = int(image_w if crop_w is None else crop_w)
    if target_w2c.shape[-2:] == (3, 4):
        ext = target_w2c.float()
    elif target_w2c.shape[-2:] == (4, 4):
        ext = target_w2c[..., :3, :4].float()
    else:
        raise ValueError(f"Unsupported target_w2c shape: {tuple(target_w2c.shape)}")
    intr = target_intrinsics.float()
    pts_h = torch.cat([points_world.float(), torch.ones_like(points_world[..., :1])], dim=-1)
    cam = torch.einsum("btij,bnmj->btnmi", ext, pts_h)[..., :3]
    z_raw = cam[..., 2]
    z = z_raw.clamp_min(eps)
    u = intr[:, :, 0, 0].view(b, t, 1, 1) * (cam[..., 0] / z) + intr[:, :, 0, 2].view(b, t, 1, 1)
    v = intr[:, :, 1, 1].view(b, t, 1, 1) * (cam[..., 1] / z) + intr[:, :, 1, 2].view(b, t, 1, 1)
    in_bounds = (z_raw > eps) & (u >= 0.0) & (u < float(crop_w)) & (v >= 0.0) & (v < float(crop_h))

    patch_h = float(crop_h) / float(ph)
    patch_w = float(crop_w) / float(pw)
    cell_h = patch_h / float(slot_grid)
    cell_w = patch_w / float(slot_grid)
    col = torch.floor(u / patch_w).long().clamp(0, pw - 1)
    row = torch.floor(v / patch_h).long().clamp(0, ph - 1)
    local_x = (u - col.to(dtype=u.dtype) * patch_w).clamp(0.0, patch_w - eps)
    local_y = (v - row.to(dtype=v.dtype) * patch_h).clamp(0.0, patch_h - eps)
    sub_x = torch.floor(local_x / cell_w).long().clamp(0, slot_grid - 1)
    sub_y = torch.floor(local_y / cell_h).long().clamp(0, slot_grid - 1)
    view_offset = torch.arange(t, device=points_world.device, dtype=torch.long).view(
        1, t, 1, 1
    ) * int(ph * pw)
    patch = view_offset + row * int(pw) + col
    slot = sub_y * int(slot_grid) + sub_x
    uv_px = torch.stack([u, v], dim=-1)
    uv01 = torch.stack([(u + 0.5) / float(image_w), (v + 0.5) / float(image_h)], dim=-1)
    return ProjectedPoints(
        uv_px=uv_px, uv01=uv01, z=z_raw, in_bounds=in_bounds, patch=patch, slot=slot
    )


def _regular_patch_slot_indices(
    patch_size: int, slot_grid: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    patch_size = int(patch_size)
    slot_grid = int(slot_grid)
    if slot_grid <= 0:
        raise ValueError(f"slot_grid must be positive, got {slot_grid}")
    if slot_grid > patch_size:
        raise ValueError(f"slot_grid={slot_grid} cannot exceed patch_size={patch_size}")
    # Deterministic cell-center samples. For patch_size=14, slot_grid=7 this
    # selects pixel indices [1, 3, 5, 7, 9, 11, 13] on both axes.
    idx = torch.floor(
        (torch.arange(slot_grid, device=device, dtype=torch.float32) + 0.5) * patch_size / slot_grid
    )
    idx = idx.long().clamp(0, patch_size - 1)
    yy, xx = torch.meshgrid(idx, idx, indexing="ij")
    return yy.reshape(-1), xx.reshape(-1)
