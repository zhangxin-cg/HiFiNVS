from __future__ import annotations

import torch
import torch.nn.functional as F
from addict import Dict

from ...geometry.rays import view_ray9
from .geometry import (
    _as_homogeneous,
    _build_ray9_from_points,
    _normalize_depth_map,
    _patch_slot_uv01,
    _patch_slot_values,
    _regular_patch_slot_indices,
    _sincos_2d_from_uv,
    scene_scale_from_cameras,
)
from .routing import build_gaussian_reprojection_view_graph


def _sample_view_slots(fmap: torch.Tensor, uv01: torch.Tensor) -> torch.Tensor:
    b, v, p, m, _ = uv01.shape
    grid = uv01.reshape(b * v, p * m, 1, 2).float() * 2.0 - 1.0
    # CUDA grid_sample bf16 support varies by PyTorch/gsplat environment.
    # Sample geometry in fp32, then immediately return the compact feature
    # dtype so the large slot tensor never remains fp32.
    with torch.autocast(device_type=fmap.device.type, enabled=False):
        sampled = F.grid_sample(
            fmap.float().reshape(b * v, fmap.shape[2], fmap.shape[3], fmap.shape[4]),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
    sampled = sampled.to(dtype=fmap.dtype)
    sampled = sampled.squeeze(-1).transpose(1, 2).reshape(b, v, p, m, fmap.shape[2])
    return sampled


def _sample_edge_slots(
    fmap: torch.Tensor, batch_idx: int, view_idx: int, uv01: torch.Tensor
) -> torch.Tensor:
    q, m, _ = uv01.shape
    grid = uv01.reshape(1, q * m, 1, 2).float() * 2.0 - 1.0
    with torch.autocast(device_type=fmap.device.type, enabled=False):
        sampled = F.grid_sample(
            fmap[batch_idx, view_idx : view_idx + 1].float(),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
    sampled = sampled.to(dtype=fmap.dtype)
    return sampled.squeeze(0).squeeze(-1).transpose(0, 1).reshape(q, m, fmap.shape[2])


def _slot_to_patch(refiner, slot: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(dtype=slot.dtype).unsqueeze(-1)
    flat = torch.cat([slot * mask_f, mask_f], dim=-1).reshape(*slot.shape[:-2], -1)
    return refiner.patch_proj(flat)


def _build_source_tokens(
    refiner,
    *,
    source_rgb: torch.Tensor,
    source_maps: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    source_means_world: torch.Tensor,
    cam0: torch.Tensor,
    uv_src: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> torch.Tensor:
    high_dim_dtype = refiner._active_high_dim_dtype(source_rgb.device)
    rgb = _patch_slot_values(source_rgb, refiner.patch_size, refiner.subgrid, crop_h, crop_w)
    slot_y, slot_x = _regular_patch_slot_indices(
        refiner.patch_size, refiner.subgrid, source_rgb.device
    )
    pts = source_means_world[:, :, :crop_h, :crop_w].reshape(
        source_rgb.shape[0],
        source_rgb.shape[1],
        crop_h // refiner.patch_size,
        refiner.patch_size,
        crop_w // refiner.patch_size,
        refiner.patch_size,
        3,
    )
    pts = pts.permute(0, 1, 2, 4, 3, 5, 6)
    pts = pts[:, :, :, :, slot_y, slot_x].reshape(
        source_rgb.shape[0],
        source_rgb.shape[1],
        (crop_h // refiner.patch_size) * (crop_w // refiner.patch_size),
        refiner.subgrid * refiner.subgrid,
        3,
    )
    f0 = _sample_view_slots(source_maps[0], uv_src)
    f1 = _sample_view_slots(source_maps[1], uv_src)
    f2 = _sample_view_slots(source_maps[2], uv_src)
    ray9 = _build_ray9_from_points(cam0, pts.detach())
    mask = torch.ones(f0.shape[:-1], device=f0.device, dtype=torch.bool)
    pe = _sincos_2d_from_uv(
        uv_src,
        refiner.pe_dim,
        image_h=source_rgb.shape[-2],
        image_w=source_rgb.shape[-1],
    ).to(dtype=high_dim_dtype)
    with refiner._high_dim_autocast(source_rgb.device):
        slot = (
            refiner.feat0_proj(f0)
            + refiner.feat1_proj(f1)
            + refiner.feat2_proj(f2)
            + refiner.rgb_proj(rgb)
            + refiner.ray_proj(ray9)
            + refiner.pe_proj(pe)
        )
        return _slot_to_patch(refiner, slot, mask).to(dtype=high_dim_dtype)


def _prepare_feedback(
    refiner,
    *,
    source_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    render_rgb0: torch.Tensor,
    source_means_world: torch.Tensor,
    target_depth: torch.Tensor,
    cam0_w2c: torch.Tensor,
    source_intrinsics: torch.Tensor,
    target_w2c: torch.Tensor,
    target_intrinsics: torch.Tensor,
    residual_scale_target_w2c: torch.Tensor,
) -> Dict:
    b, s, _, h, w = source_rgb.shape
    t = int(target_rgb.shape[1])
    if t <= 0:
        raise ValueError("SourceCameraUpdater requires at least one target/render view.")
    crop_h = (int(h) // refiner.patch_size) * refiner.patch_size
    crop_w = (int(w) // refiner.patch_size) * refiner.patch_size
    ph, pw = crop_h // refiner.patch_size, crop_w // refiner.patch_size

    cam0 = _as_homogeneous(cam0_w2c).float()
    target_w2c = _as_homogeneous(target_w2c).float()
    scale_target_w2c = _as_homogeneous(residual_scale_target_w2c).detach().float()
    source_intrinsics = source_intrinsics.float()
    target_intrinsics = target_intrinsics.float()
    target_depth = _normalize_depth_map(target_depth, "target_depth").detach().float()
    if int(target_depth.shape[1]) != t:
        raise ValueError(
            f"target depth view count {target_depth.shape[1]} does not match target RGB T={t}"
        )
    if tuple(source_means_world.shape[:2]) != (b, s):
        raise ValueError(
            f"source_means_world must start with [B,S], got {tuple(source_means_world.shape)} for B,S={(b, s)}"
        )
    scale = scene_scale_from_cameras(torch.cat([cam0.detach(), scale_target_w2c.detach()], dim=1))
    high_dim_dtype = refiner._active_high_dim_dtype(source_rgb.device)

    with torch.no_grad():
        graph = build_gaussian_reprojection_view_graph(
            source_means_world=source_means_world.detach(),
            source_valid=None,
            target_depth=target_depth,
            target_w2c=target_w2c,
            target_intrinsics=target_intrinsics,
            image_h=h,
            image_w=w,
            patch_size=refiner.patch_size,
            slot_grid=refiner.subgrid,
            max_observation_views=refiner.max_observation_views,
            depth_rel_thresh=refiner.depth_rel_thresh,
            min_coverage=refiner.min_coverage,
            query_chunk=refiner.query_chunk,
        )
        observation_view_idx = graph.observation_view_idx
    uv_src = _patch_slot_uv01(
        batch=b,
        views=s,
        ph=ph,
        pw=pw,
        patch_size=refiner.patch_size,
        subgrid=refiner.subgrid,
        image_h=h,
        image_w=w,
        device=source_rgb.device,
        dtype=source_rgb.dtype,
    )
    with torch.no_grad():
        source_maps = refiner.image_feature(
            source_rgb.detach(),
            output_dtype=high_dim_dtype,
        )
    q_src = _build_source_tokens(
        refiner,
        source_rgb=source_rgb.detach(),
        source_maps=source_maps,
        source_means_world=source_means_world.detach(),
        cam0=cam0.detach(),
        uv_src=uv_src,
        crop_h=crop_h,
        crop_w=crop_w,
    )
    with torch.no_grad():
        render_maps = refiner.image_feature(render_rgb0.detach(), output_dtype=high_dim_dtype)
        gt_maps = source_maps
        residual_maps = tuple(gt - render for gt, render in zip(gt_maps, render_maps))
        residual_rgb = (target_rgb - render_rgb0).detach()
    cand_valid = graph.edge_valid.bool() & graph.edge_slot_valid.any(dim=-1)
    y_proj = projected_evidence(
        refiner,
        render_maps=render_maps,
        residual_maps=residual_maps,
        render_rgb=render_rgb0.detach(),
        residual_rgb=residual_rgb,
        observation_view_idx=observation_view_idx,
        uv01=graph.edge_uv01,
        slot_valid=graph.edge_slot_valid,
        candidate_valid=cand_valid,
        target_w2c=target_w2c.detach(),
        target_intrinsics=target_intrinsics.detach(),
        image_h=h,
        image_w=w,
        out_dtype=q_src.dtype,
    )
    del graph, render_maps, residual_maps, residual_rgb
    del source_maps, gt_maps
    patch_uv = uv_src.mean(dim=-2)
    patch_pe = 0.1 * _sincos_2d_from_uv(patch_uv, refiner.dim, image_h=h, image_w=w).to(
        dtype=q_src.dtype
    )
    del uv_src, patch_uv

    return q_src, y_proj, cand_valid, patch_pe, cam0, scale


def projected_evidence(
    refiner,
    *,
    render_maps,
    residual_maps,
    render_rgb,
    residual_rgb,
    observation_view_idx,
    uv01,
    slot_valid,
    candidate_valid,
    target_w2c,
    target_intrinsics,
    image_h,
    image_w,
    out_dtype,
):
    """Sample whole observation views, then batch independent candidate MLPs."""
    if torch.is_grad_enabled():
        raise RuntimeError("Fast evidence is inference-only; use inference_mode/no_grad")
    b, s, p, k, m, _ = uv01.shape
    t = render_rgb.shape[1]
    out = uv01.new_zeros((b * s * p * k, refiner.dim), dtype=out_dtype)
    paired = tuple(torch.cat((r, e), dim=2) for r, e in zip(render_maps, residual_maps))
    paired_rgb = torch.cat((render_rgb, residual_rgb), dim=2)
    pending = []
    pending_count = 0

    def flush():
        if not pending:
            return
        indices, f0, f1, f2, rgb, rays, uv, mask = (
            torch.cat(values, dim=0) if len(values) > 1 else values[0] for values in zip(*pending)
        )
        # Bound only dense learned activations; sampling does not duplicate maps.
        for start in range(0, len(indices), refiner.evidence_chunk):
            end = start + refiner.evidence_chunk
            r0, e0 = f0[start:end].split(render_maps[0].shape[2], dim=-1)
            r1, e1 = f1[start:end].split(render_maps[1].shape[2], dim=-1)
            r2, e2 = f2[start:end].split(render_maps[2].shape[2], dim=-1)
            rr, er = rgb[start:end].split(render_rgb.shape[2], dim=-1)
            valid = mask[start:end]
            pe = _sincos_2d_from_uv(
                uv[start:end], refiner.pe_dim, image_h=image_h, image_w=image_w
            ).to(out_dtype)
            with refiner._high_dim_autocast(out.device):
                slot = (
                    refiner.feat0_proj(r0)
                    + refiner.feat1_proj(r1)
                    + refiner.feat2_proj(r2)
                    + refiner.rgb_proj(rr)
                    + refiner.ray_proj(rays[start:end])
                    + refiner.pe_proj(pe)
                    + refiner.mask_proj(valid.float().unsqueeze(-1))
                )
                slot = (
                    slot
                    + refiner.res0_proj(e0)
                    + refiner.res1_proj(e1)
                    + refiner.res2_proj(e2)
                    + refiner.rgb_res_proj(er)
                )
                out[indices[start:end]] = _slot_to_patch(refiner, slot, valid).to(out_dtype)
        pending.clear()

    for bi in range(b):
        obs = observation_view_idx[bi].clamp(0, t - 1).reshape(-1)
        valid = candidate_valid[bi].reshape(-1)
        for ti in range(t):
            idx = (valid & (obs == ti)).nonzero(as_tuple=False).flatten()
            if len(idx) == 0:
                continue
            uv = uv01[bi].reshape(-1, m, 2).index_select(0, idx).float()
            mask = slot_valid[bi].reshape(-1, m).index_select(0, idx).bool()
            samples = tuple(_sample_edge_slots(f, bi, ti, uv) for f in paired)
            rgb = _sample_edge_slots(paired_rgb, bi, ti, uv)
            rays = view_ray9(target_w2c[bi, ti], target_intrinsics[bi, ti], uv, image_h, image_w)
            pending.append((idx + bi * s * p * k, *samples, rgb, rays, uv, mask))
            pending_count += len(idx)
            del idx, samples, rgb, rays, uv, mask
            if pending_count >= refiner.evidence_chunk:
                flush()
                pending_count = 0
    flush()
    with refiner._high_dim_autocast(out.device):
        return refiner.evidence_norm(out.reshape(b, s, p, k, refiner.dim)).to(out_dtype)
