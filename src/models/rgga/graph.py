from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ...geometry.projection import project_points_to_views


def _segment_topk_patch_edges(
    q_patch: torch.Tensor,
    t_patch: torch.Tensor,
    score: torch.Tensor,
    dist: torch.Tensor,
    num_patches: int,
    max_neighbors: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = t_patch.new_zeros((num_patches, max_neighbors), dtype=torch.long)
    valid = torch.zeros((num_patches, max_neighbors), device=t_patch.device, dtype=torch.bool)
    if q_patch.numel() == 0:
        return idx, valid

    order = torch.argsort(dist.float(), stable=True)
    order = order[torch.argsort(-score[order].float(), stable=True)]
    order = order[torch.argsort(q_patch[order], stable=True)]
    q = q_patch[order]
    t = t_patch[order]
    pos = torch.arange(q.numel(), device=q.device)
    new_group = torch.ones_like(q, dtype=torch.bool)
    new_group[1:] = q[1:] != q[:-1]
    group_start = torch.where(new_group, pos, torch.zeros_like(pos)).cummax(dim=0).values
    rank = pos - group_start
    keep = rank < int(max_neighbors)
    q_keep = q[keep]
    r_keep = rank[keep]
    idx[q_keep, r_keep] = t[keep]
    valid[q_keep, r_keep] = True
    return idx, valid


def build_reprojection_patch_graph(
    subpoints: torch.Tensor,
    subpoint_valid: torch.Tensor,
    subpoint_normals: torch.Tensor,
    subpoint_normal_valid: torch.Tensor,
    depth: torch.Tensor,
    extrinsics_w2c: torch.Tensor,
    intrinsics: torch.Tensor,
    num_views: int,
    ph: int,
    pw: int,
    crop_h: int,
    crop_w: int,
    max_neighbors: int = 24,
    depth_rel_thresh: float = 0.05,
    min_coverage: float = 0.10,
    normal_min_cos: float = 0.0,
    include_same_view: bool = False,
    query_view_count: int | None = None,
    candidate_view_start: int = 0,
    candidate_view_count: int | None = None,
    query_chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    if subpoints.ndim != 4:
        raise ValueError(f"Expected subpoints [B,N,M,3], got {tuple(subpoints.shape)}")
    if subpoint_normals.shape != subpoints.shape:
        raise ValueError(
            f"subpoint_normals shape mismatch: expected {tuple(subpoints.shape)}, got {tuple(subpoint_normals.shape)}"
        )
    if subpoint_normal_valid.shape != subpoint_valid.shape:
        raise ValueError(
            "subpoint_normal_valid shape mismatch: expected "
            f"{tuple(subpoint_valid.shape)}, got {tuple(subpoint_normal_valid.shape)}"
        )
    b, n, m, _ = subpoints.shape
    p = int(ph * pw)
    if n != int(num_views) * p:
        raise ValueError(f"Expected N=num_views*ph*pw={int(num_views) * p}, got {n}")
    subgrid = int(round(math.sqrt(m)))
    if subgrid * subgrid != m:
        raise ValueError(f"Expected square subpoint count, got M={m}")
    kmax = int(max(1, min(max_neighbors, max(1, n - 1))))
    query_chunk = int(max(1, query_chunk))
    min_votes = int(math.ceil(float(m) * float(min_coverage)))
    min_votes = int(max(1, min(min_votes, m)))
    depth_rel_thresh = float(max(0.0, depth_rel_thresh))
    normal_min_cos = float(max(-1.0, min(1.0, normal_min_cos)))
    if query_view_count is None:
        query_view_count = int(num_views)
    query_view_count = int(max(0, min(int(query_view_count), int(num_views))))
    candidate_view_start = int(max(0, min(int(candidate_view_start), int(num_views))))
    if candidate_view_count is None:
        candidate_view_end = int(num_views)
    else:
        candidate_view_end = candidate_view_start + int(candidate_view_count)
    candidate_view_end = int(max(candidate_view_start, min(candidate_view_end, int(num_views))))
    if query_view_count <= 0 or candidate_view_end <= candidate_view_start:
        raise ValueError(
            "Reprojection patch graph requires positive query and candidate view counts."
        )

    if n <= 1:
        idx = subpoints.new_zeros((b, n, 1), dtype=torch.long)
        valid = torch.zeros((b, n, 1), device=subpoints.device, dtype=torch.bool)
        return idx, valid

    idx_all = []
    valid_all = []
    eps = 1e-6
    query_node_count = int(query_view_count * p)
    candidate_num_views = int(candidate_view_end - candidate_view_start)

    for bi in range(b):
        pair_parts: list[torch.Tensor] = []
        score_parts: list[torch.Tensor] = []
        dist_parts: list[torch.Tensor] = []
        target_depth = (
            depth[bi, candidate_view_start:candidate_view_end, :crop_h, :crop_w]
            .float()
            .unsqueeze(1)
        )
        target_normals_flat = subpoint_normals[bi].float().reshape(n * m, 3)
        target_normal_valid_flat = subpoint_normal_valid[bi].bool().reshape(n * m)
        ext = extrinsics_w2c[bi, candidate_view_start:candidate_view_end].float()
        intr = intrinsics[bi, candidate_view_start:candidate_view_end].float()
        target_view_ids = torch.arange(
            candidate_view_start,
            candidate_view_end,
            device=subpoints.device,
            dtype=torch.long,
        ).view(candidate_num_views, 1, 1)
        for q0 in range(0, query_node_count, query_chunk):
            q1 = min(q0 + query_chunk, query_node_count)
            q_len = q1 - q0
            pts = subpoints[bi, q0:q1].float()
            proj = project_points_to_views(
                pts.unsqueeze(0),
                ext.unsqueeze(0),
                intr.unsqueeze(0),
                image_h=crop_h,
                image_w=crop_w,
                ph=ph,
                pw=pw,
                slot_grid=subgrid,
            )
            z = proj.z[0].clamp_min(eps)
            in_bounds = proj.in_bounds[0]
            q_valid = subpoint_valid[bi, q0:q1].bool().view(1, q_len, m)
            base_valid = in_bounds & q_valid

            grid = (proj.uv01[0] * 2.0 - 1.0).reshape(candidate_num_views, q_len * m, 1, 2)
            sampled = F.grid_sample(
                target_depth,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            sampled = sampled.reshape(candidate_num_views, q_len, m)
            denom = torch.maximum(sampled, z).clamp_min(eps)
            rel_err = (sampled - z).abs() / denom
            depth_ok = base_valid & (sampled > eps) & (rel_err <= depth_rel_thresh)

            q_ids = torch.arange(q0, q1, device=subpoints.device, dtype=torch.long).view(
                1, q_len, 1
            )
            source_view_ids = (q_ids // p).expand(candidate_num_views, q_len, m)
            view_pair_ok = (
                (source_view_ids < query_view_count)
                & (target_view_ids >= candidate_view_start)
                & (target_view_ids < candidate_view_end)
            )
            if not include_same_view:
                view_pair_ok = view_pair_ok & (target_view_ids != source_view_ids)
            depth_ok = depth_ok & view_pair_ok

            target_patch = proj.patch[0] + int(candidate_view_start * p)
            target_subpoint = proj.slot[0]

            q_normals = (
                subpoint_normals[bi, q0:q1]
                .float()
                .view(1, q_len, m, 3)
                .expand(candidate_num_views, -1, -1, -1)
            )
            q_normal_valid = (
                subpoint_normal_valid[bi, q0:q1]
                .bool()
                .view(1, q_len, m)
                .expand(candidate_num_views, -1, -1)
            )
            target_flat_idx = (target_patch * m + target_subpoint).reshape(-1)
            t_normals = target_normals_flat[target_flat_idx].view(candidate_num_views, q_len, m, 3)
            t_normal_valid = target_normal_valid_flat[target_flat_idx].view(
                candidate_num_views, q_len, m
            )
            normal_pair_valid = q_normal_valid & t_normal_valid
            normal_cos = (q_normals * t_normals).sum(dim=-1)
            normal_cos = torch.nan_to_num(normal_cos, nan=-1.0, posinf=-1.0, neginf=-1.0)
            normal_ok = normal_pair_valid & (normal_cos >= normal_min_cos)

            depth_pre_normal = depth_ok
            depth_ok = depth_pre_normal & normal_ok

            q_patch = q_ids.expand(candidate_num_views, q_len, m)
            pair = (q_patch * n + target_patch)[depth_ok]
            err = rel_err[depth_ok].float()

            patch_pair_u, patch_inv = torch.unique(pair, sorted=False, return_inverse=True)
            score = torch.zeros(
                (patch_pair_u.numel(),), device=subpoints.device, dtype=torch.float32
            )
            dist_sum = torch.zeros_like(score)
            score.scatter_add_(0, patch_inv, torch.ones_like(err))
            dist_sum.scatter_add_(0, patch_inv, err)

            pair_parts.append(patch_pair_u)
            score_parts.append(score)
            dist_parts.append(dist_sum)

        if len(pair_parts) == 0:
            empty = subpoints.new_zeros((0,), dtype=torch.long)
            idx_b, valid_b = _segment_topk_patch_edges(
                empty, empty, empty.float(), empty.float(), n, kmax
            )
        else:
            pair = torch.cat(pair_parts, dim=0)
            score = torch.cat(score_parts, dim=0)
            dist_sum = torch.cat(dist_parts, dim=0)
            patch_pair_u, patch_inv = torch.unique(pair, sorted=False, return_inverse=True)
            score_u = torch.zeros(
                (patch_pair_u.numel(),), device=subpoints.device, dtype=torch.float32
            )
            dist_sum_u = torch.zeros_like(score_u)
            score_u.scatter_add_(0, patch_inv, score)
            dist_sum_u.scatter_add_(0, patch_inv, dist_sum)
            keep = score_u >= float(min_votes)
            q_patch = patch_pair_u[keep] // n
            t_patch = patch_pair_u[keep] % n
            score_keep = score_u[keep]
            dist_keep = dist_sum_u[keep] / score_keep.clamp_min(1.0)
            idx_b, valid_b = _segment_topk_patch_edges(
                q_patch.long(),
                t_patch.long(),
                score_keep,
                dist_keep,
                n,
                kmax,
            )
        idx_all.append(idx_b)
        valid_all.append(valid_b)

    idx = torch.stack(idx_all, dim=0)
    valid = torch.stack(valid_all, dim=0)
    return idx, valid
