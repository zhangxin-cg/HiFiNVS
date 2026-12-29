from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ...geometry.projection import _regular_patch_slot_indices, project_points_to_views


@dataclass
class GaussianReprojectionViewGraph:
    observation_view_idx: torch.Tensor
    edge_valid: torch.Tensor
    edge_uv01: torch.Tensor
    edge_slot_valid: torch.Tensor


def build_gaussian_reprojection_view_graph(
    *,
    source_means_world: torch.Tensor,
    source_valid: torch.Tensor | None,
    target_depth: torch.Tensor,
    target_w2c: torch.Tensor,
    target_intrinsics: torch.Tensor,
    image_h: int,
    image_w: int,
    patch_size: int = 14,
    slot_grid: int = 14,
    max_observation_views: int = 12,
    depth_rel_thresh: float = 0.10,
    min_coverage: float = 0.10,
    query_chunk: int = 256,
) -> GaussianReprojectionViewGraph:
    """Build one complete source-aligned evidence candidate per observation view.

    Each candidate keeps all ``slot_grid ** 2`` source slots and masks slots
    outside the image or occluded in the detached G0 render depth.
    """
    if source_means_world.ndim != 5:
        raise ValueError(
            f"Expected source_means_world [B,S,H,W,3], got {tuple(source_means_world.shape)}"
        )
    if target_depth.ndim == 5 and int(target_depth.shape[2]) == 1:
        target_depth = target_depth[:, :, 0]
    if target_depth.ndim != 4:
        raise ValueError(f"Expected target_depth [B,T,H,W], got {tuple(target_depth.shape)}")
    b, s, h, w, _ = source_means_world.shape
    t = int(target_depth.shape[1])
    if t <= 0:
        raise ValueError("View-grouped reprojection graph requires at least one observation view.")
    if int(h) != int(image_h) or int(w) != int(image_w):
        raise ValueError(
            f"source_means resolution {(h, w)} does not match image shape {(image_h, image_w)}"
        )
    crop_h = (int(image_h) // int(patch_size)) * int(patch_size)
    crop_w = (int(image_w) // int(patch_size)) * int(patch_size)
    ph, pw = crop_h // int(patch_size), crop_w // int(patch_size)
    p = int(ph * pw)
    m = int(slot_grid * slot_grid)
    if int(slot_grid) <= 0 or int(slot_grid) > int(patch_size):
        raise ValueError(f"slot_grid={slot_grid} must be in [1, patch_size={patch_size}]")
    kmax = int(max(1, min(int(max_observation_views), t)))
    min_votes = int(max(1, min(m, math.ceil(float(m) * float(min_coverage)))))
    query_chunk = int(max(1, query_chunk))
    eps = 1e-6

    slot_y, slot_x = _regular_patch_slot_indices(patch_size, slot_grid, source_means_world.device)
    pts_patch = source_means_world[:, :, :crop_h, :crop_w].reshape(
        b, s, ph, patch_size, pw, patch_size, 3
    )
    pts_patch = pts_patch.permute(0, 1, 2, 4, 3, 5, 6)
    pts = pts_patch[:, :, :, :, slot_y, slot_x].reshape(b, s * p, m, 3).detach()
    if source_valid is None:
        valid_src = torch.ones((b, s, crop_h, crop_w), device=pts.device, dtype=torch.bool)
    else:
        if source_valid.ndim == 5 and int(source_valid.shape[2]) == 1:
            source_valid = source_valid[:, :, 0]
        if source_valid.ndim != 4:
            raise ValueError(
                f"source_valid must be [B,S,H,W] or None, got {tuple(source_valid.shape)}"
            )
        valid_src = source_valid[:, :, :crop_h, :crop_w].bool()
    valid_src = valid_src.reshape(b, s, ph, patch_size, pw, patch_size)
    valid_src = valid_src.permute(0, 1, 2, 4, 3, 5)
    valid_src = valid_src[:, :, :, :, slot_y, slot_x].reshape(b, s * p, m)

    view_out = pts.new_zeros((b, s * p, kmax), dtype=torch.long)
    edge_valid_out = torch.zeros((b, s * p, kmax), device=pts.device, dtype=torch.bool)
    uv_out = pts.new_zeros((b, s * p, kmax, m, 2), dtype=torch.float32)
    slot_valid_out = torch.zeros((b, s * p, kmax, m), device=pts.device, dtype=torch.bool)
    for bi in range(b):
        depth_map = target_depth[bi].float().unsqueeze(1)
        for q0 in range(0, s * p, query_chunk):
            q1 = min(q0 + query_chunk, s * p)
            q_len = q1 - q0
            proj = project_points_to_views(
                pts[bi : bi + 1, q0:q1],
                target_w2c[bi : bi + 1],
                target_intrinsics[bi : bi + 1],
                image_h=image_h,
                image_w=image_w,
                crop_h=crop_h,
                crop_w=crop_w,
                ph=ph,
                pw=pw,
                slot_grid=slot_grid,
            )
            uv = proj.uv01[0]
            grid = uv.reshape(t, q_len * m, 1, 2) * 2.0 - 1.0
            sampled = F.grid_sample(
                depth_map,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).reshape(t, q_len, m)
            z = proj.z[0]
            rel_err = (sampled - z).abs() / torch.maximum(sampled, z).clamp_min(eps)
            q_valid = valid_src[bi, q0:q1].view(1, q_len, m)
            slot_valid = (
                q_valid & proj.in_bounds[0] & (sampled > eps) & (rel_err <= float(depth_rel_thresh))
            )
            coverage = slot_valid.sum(dim=-1)
            candidate_valid = coverage >= int(min_votes)
            mean_error = (rel_err * slot_valid.float()).sum(dim=-1) / coverage.clamp_min(1).float()
            mean_error = mean_error.masked_fill(~candidate_valid, float("inf"))

            # Stable lexicographic order: coverage desc, mean error asc,
            # observation-view index asc.  The input index order supplies the
            # final deterministic tie break.
            order = torch.argsort(mean_error, dim=0, stable=True)
            coverage_by_error = coverage.gather(0, order)
            coverage_rank = torch.argsort(
                coverage_by_error,
                dim=0,
                descending=True,
                stable=True,
            )
            selected = order.gather(0, coverage_rank)[:kmax].transpose(0, 1)

            candidate_q = candidate_valid.transpose(0, 1)
            uv_q = uv.permute(1, 0, 2, 3)
            slot_valid_q = slot_valid.permute(1, 0, 2)
            selected_slots = slot_valid_q.gather(
                1,
                selected[..., None].expand(q_len, kmax, m),
            )
            selected_valid = candidate_q.gather(1, selected)
            selected_slots &= selected_valid[..., None]

            view_out[bi, q0:q1] = selected
            edge_valid_out[bi, q0:q1] = selected_valid
            uv_out[bi, q0:q1] = uv_q.gather(
                1,
                selected[..., None, None].expand(q_len, kmax, m, 2),
            )
            slot_valid_out[bi, q0:q1] = selected_slots
    return GaussianReprojectionViewGraph(
        observation_view_idx=view_out.reshape(b, s, p, kmax),
        edge_valid=edge_valid_out.reshape(b, s, p, kmax),
        edge_uv01=uv_out.reshape(b, s, p, kmax, m, 2),
        edge_slot_valid=slot_valid_out.reshape(b, s, p, kmax, m),
    )
