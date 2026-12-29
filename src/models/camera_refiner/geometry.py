from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from depth_anything_3.model.utils.head_utils import make_sincos_pos_embed


def _autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype == torch.bfloat16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _as_homogeneous(w2c: torch.Tensor) -> torch.Tensor:
    if w2c.shape[-2:] != (4, 4):
        raise ValueError(f"Camera Refiner requires homogeneous W2C, got {tuple(w2c.shape)}")
    return w2c


def _so3_exp(rotvec: torch.Tensor) -> torch.Tensor:
    rv = rotvec.float()
    x, y, z = rv.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack(
        [
            zero,
            -z,
            y,
            z,
            zero,
            -x,
            -y,
            x,
            zero,
        ],
        dim=-1,
    ).reshape(*rv.shape[:-1], 3, 3)
    return torch.matrix_exp(k).to(dtype=rotvec.dtype)


def _camera_centers(w2c: torch.Tensor) -> torch.Tensor:
    return torch.linalg.inv(_as_homogeneous(w2c).float())[..., :3, 3]


def scene_scale_from_cameras(w2c: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    centers = _camera_centers(w2c)
    b, v, _ = centers.shape
    dist = (centers.unsqueeze(2) - centers.unsqueeze(1)).norm(dim=-1)
    mask = torch.triu(torch.ones((v, v), device=centers.device, dtype=torch.bool), diagonal=1)
    return dist[:, mask].median(dim=-1).values.clamp_min(float(eps))


def compose_bounded_se3(
    cam0_w2c: torch.Tensor,
    raw_delta: torch.Tensor,
    scene_scale: torch.Tensor,
    max_rot_deg: float,
    max_trans_rel: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    cam0 = _as_homogeneous(cam0_w2c).float()
    raw = torch.nan_to_num(raw_delta.float(), nan=0.0, posinf=0.0, neginf=0.0)

    def _bound_vector(x: torch.Tensor, limit: torch.Tensor | float) -> torch.Tensor:
        norm = x.norm(dim=-1, keepdim=True)
        scale = torch.where(
            norm > 1e-8,
            torch.tanh(norm) / norm.clamp_min(1e-8),
            torch.ones_like(norm),
        )
        return x * scale * limit

    rot = _bound_vector(raw[..., :3], math.radians(float(max_rot_deg)))
    trans = _bound_vector(raw[..., 3:], float(max_trans_rel) * scene_scale[:, None, None])
    delta = (
        torch.eye(4, device=cam0.device, dtype=torch.float32)
        .view(1, 1, 4, 4)
        .repeat(*cam0.shape[:2], 1, 1)
    )
    delta[..., :3, :3] = _so3_exp(rot)
    delta[..., :3, 3] = trans
    return delta @ cam0.detach(), torch.cat([rot, trans], dim=-1)


def _intrinsics_to_vec(intrinsics: torch.Tensor, image_h: int, image_w: int) -> torch.Tensor:
    k = intrinsics.float()
    fx = k[..., 0, 0].clamp_min(1e-6)
    fy = k[..., 1, 1].clamp_min(1e-6)
    cx = k[..., 0, 2] / float(image_w)
    cy = k[..., 1, 2] / float(image_h)
    return torch.stack([torch.log(fx), torch.log(fy), cx, cy], dim=-1)


def compose_bounded_intrinsics(
    source_intrinsics0: torch.Tensor,
    target_intrinsics0: torch.Tensor,
    raw_delta: torch.Tensor,
    *,
    image_h: int,
    image_w: int,
    max_focal_log: float,
    max_principal_norm: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    src0 = source_intrinsics0.float()
    tgt0 = target_intrinsics0.float()
    raw = torch.nan_to_num(raw_delta.float(), nan=0.0, posinf=0.0, neginf=0.0)
    delta = torch.cat(
        [
            torch.tanh(raw[..., :2]) * float(max_focal_log),
            torch.tanh(raw[..., 2:]) * float(max_principal_norm),
        ],
        dim=-1,
    )

    base = src0[:, 0]
    fx = base[:, 0, 0].clamp_min(1e-6) * torch.exp(delta[:, 0])
    fy = base[:, 1, 1].clamp_min(1e-6) * torch.exp(delta[:, 1])
    cx = base[:, 0, 2] + delta[:, 2] * float(image_w)
    cy = base[:, 1, 2] + delta[:, 3] * float(image_h)
    row0 = torch.stack([fx, base[:, 0, 1], cx], dim=-1)
    row1 = torch.stack([base[:, 1, 0], fy, cy], dim=-1)
    row2 = base[:, 2, :]
    k1 = torch.stack([row0, row1, row2], dim=1)
    src1 = (
        k1[:, None]
        .expand(-1, int(src0.shape[1]), -1, -1)
        .contiguous()
        .to(dtype=source_intrinsics0.dtype)
    )
    tgt1 = (
        k1[:, None]
        .expand(-1, int(tgt0.shape[1]), -1, -1)
        .contiguous()
        .to(dtype=target_intrinsics0.dtype)
    )
    return src1, tgt1, delta


def _sincos_2d_from_uv(
    uv01: torch.Tensor,
    dim: int,
    *,
    image_h: int,
    image_w: int,
    omega_0: float = 100.0,
) -> torch.Tensor:
    if dim % 4 != 0:
        raise ValueError(f"2D sincos dim must be divisible by 4, got {dim}")
    aspect = float(image_w) / float(image_h)
    diag = math.sqrt(aspect * aspect + 1.0)
    xy = torch.stack(
        [
            (uv01[..., 0] * 2.0 - 1.0) * (aspect / diag),
            (uv01[..., 1] * 2.0 - 1.0) * (1.0 / diag),
        ],
        dim=-1,
    )
    shape = xy.shape[:-1]
    emb_x = make_sincos_pos_embed(dim // 2, xy[..., 0], omega_0=omega_0)
    emb_y = make_sincos_pos_embed(dim // 2, xy[..., 1], omega_0=omega_0)
    return torch.cat([emb_x, emb_y], dim=-1).reshape(*shape, dim)


def _build_ray9_from_points(cam_w2c: torch.Tensor, points_world: torch.Tensor) -> torch.Tensor:
    origins = _camera_centers(cam_w2c).to(dtype=points_world.dtype)
    dirs = F.normalize(points_world - origins[:, :, None, None, :], dim=-1, eps=1e-6)
    moment = torch.cross(origins[:, :, None, None, :].expand_as(dirs), dirs, dim=-1)
    return torch.cat([origins[:, :, None, None, :].expand_as(dirs), dirs, moment], dim=-1)


def _regular_patch_slot_indices(
    patch_size: int, subgrid: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    patch_size = int(patch_size)
    subgrid = int(subgrid)
    if subgrid <= 0:
        raise ValueError(f"subgrid must be positive, got {subgrid}")
    if subgrid > patch_size:
        raise ValueError(f"subgrid={subgrid} cannot exceed patch_size={patch_size}")
    idx = torch.floor(
        (torch.arange(subgrid, device=device, dtype=torch.float32) + 0.5) * patch_size / subgrid
    )
    idx = idx.long().clamp(0, patch_size - 1)
    yy, xx = torch.meshgrid(idx, idx, indexing="ij")
    return yy.reshape(-1), xx.reshape(-1)


def _patch_slot_uv01(
    *,
    batch: int,
    views: int,
    ph: int,
    pw: int,
    patch_size: int,
    subgrid: int,
    image_h: int,
    image_w: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    slot_y, slot_x = _regular_patch_slot_indices(patch_size, subgrid, device)
    row = torch.arange(ph, device=device, dtype=dtype).view(ph, 1, 1)
    col = torch.arange(pw, device=device, dtype=dtype).view(1, pw, 1)
    sy = slot_y.to(dtype=dtype).view(1, 1, -1)
    sx = slot_x.to(dtype=dtype).view(1, 1, -1)
    uv = torch.stack(
        [
            (col * patch_size + sx + 0.5).expand(ph, pw, subgrid * subgrid) / float(image_w),
            (row * patch_size + sy + 0.5).expand(ph, pw, subgrid * subgrid) / float(image_h),
        ],
        dim=-1,
    ).reshape(1, 1, ph * pw, subgrid * subgrid, 2)
    return uv.expand(batch, views, ph * pw, subgrid * subgrid, 2)


def _patch_slot_values(
    x: torch.Tensor, patch_size: int, subgrid: int, crop_h: int, crop_w: int
) -> torch.Tensor:
    # [B,V,C,H,W] -> [B,V,P,M,C], fixed source pixel order.
    b, v, c, _, _ = x.shape
    ph, pw = crop_h // patch_size, crop_w // patch_size
    slot_y, slot_x = _regular_patch_slot_indices(patch_size, subgrid, x.device)
    y = x[:, :, :, :crop_h, :crop_w].reshape(b, v, c, ph, patch_size, pw, patch_size)
    y = y.permute(0, 1, 3, 5, 4, 6, 2).contiguous()
    return y[:, :, :, :, slot_y, slot_x].reshape(b, v, ph * pw, subgrid * subgrid, c)


def _normalize_depth_map(depth: torch.Tensor, name: str) -> torch.Tensor:
    if depth.ndim != 4:
        raise ValueError(f"{name} must have shape [B,V,H,W], got {tuple(depth.shape)}")
    return depth
