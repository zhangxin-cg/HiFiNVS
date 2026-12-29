from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from depth_anything_3.utils.geometry import as_homogeneous


@dataclass
class MatchBAOutput:
    target_extr: torch.Tensor
    stats: dict[str, Any]


from hifinvs.rendering.renderer import render_views as _render_rgbd

from .xfeat import XFeatMatcher


def _sample_depth_nearest(depth: torch.Tensor, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    (h, w) = (int(depth.shape[-2]), int(depth.shape[-1]))
    xi = np.rint(xy[:, 0]).astype(np.int64)
    yi = np.rint(xy[:, 1]).astype(np.int64)
    valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    if not np.any(valid):
        return (np.empty((0,), dtype=np.float32), valid)
    depth_np = depth.detach().float().cpu().numpy()
    z = depth_np[yi[valid], xi[valid]].astype(np.float32, copy=False)
    z_ok = np.isfinite(z) & (z > 1e-06)
    out_valid = valid.copy()
    valid_idx = np.flatnonzero(valid)
    out_valid[valid_idx[~z_ok]] = False
    return (z[z_ok], out_valid)


def _backproject_world(
    xy: np.ndarray, depth: torch.Tensor, k_pix: np.ndarray, current_w2c: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    (z, valid) = _sample_depth_nearest(depth, xy)
    if z.shape[0] == 0:
        return (np.empty((0, 3), dtype=np.float32), valid)
    xy_valid = xy[valid]
    ones = np.ones((xy_valid.shape[0], 1), dtype=np.float32)
    pix = np.concatenate([xy_valid.astype(np.float32), ones], axis=1)
    x_cam = (np.linalg.inv(k_pix).astype(np.float32) @ pix.T).T * z[:, None]
    x_cam_h = np.concatenate([x_cam, ones], axis=1)
    x_world = (np.linalg.inv(current_w2c).astype(np.float32) @ x_cam_h.T).T[:, :3]
    return (x_world.astype(np.float32, copy=False), valid)


def _pose_delta_stats(old_w2c: np.ndarray, new_w2c: np.ndarray) -> tuple[float, float]:
    rel = new_w2c @ np.linalg.inv(old_w2c)
    trace = float(np.trace(rel[:3, :3]))
    cos = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return (float(math.degrees(math.acos(cos))), float(np.linalg.norm(rel[:3, 3])))


def _solve_pnp(
    render_xy: np.ndarray,
    target_xy: np.ndarray,
    depth: torch.Tensor,
    k_pix: np.ndarray,
    current_w2c: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError("OpenCV cv2 is required for target pose match-BA.") from exc
    n_match = int(min(render_xy.shape[0], target_xy.shape[0]))
    if n_match < 16:
        return (
            current_w2c,
            {"accepted": False, "reason": "too_few_matches", "num_matches": n_match},
        )
    current_np = current_w2c.detach().float().cpu().numpy()
    (obj, valid) = _backproject_world(render_xy[:n_match], depth, k_pix, current_np)
    img = target_xy[:n_match][valid].astype(np.float32, copy=False)
    if obj.shape[0] < 12:
        return (
            current_w2c,
            {
                "accepted": False,
                "reason": "too_few_valid_3d",
                "num_matches": n_match,
                "num_valid_3d": int(obj.shape[0]),
            },
        )
    flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP)
    (success, rvec, tvec, inliers) = cv2.solvePnPRansac(
        obj,
        img,
        k_pix.astype(np.float64),
        None,
        iterationsCount=100,
        reprojectionError=5.0,
        confidence=0.999,
        flags=flag,
    )
    if not success or inliers is None or int(len(inliers)) < 8:
        return (
            current_w2c,
            {
                "accepted": False,
                "reason": "pnp_rejected",
                "num_matches": n_match,
                "num_valid_3d": int(obj.shape[0]),
            },
        )
    inlier_idx = inliers.reshape(-1)
    try:
        if hasattr(cv2, "solvePnPRefineLM"):
            (rvec, tvec) = cv2.solvePnPRefineLM(
                obj[inlier_idx], img[inlier_idx], k_pix.astype(np.float64), None, rvec, tvec
            )
        elif hasattr(cv2, "solvePnPRefineVVS"):
            (rvec, tvec) = cv2.solvePnPRefineVVS(
                obj[inlier_idx], img[inlier_idx], k_pix.astype(np.float64), None, rvec, tvec
            )
    except Exception:
        pass
    (proj, _) = cv2.projectPoints(obj[inlier_idx], rvec, tvec, k_pix.astype(np.float64), None)
    reproj = np.linalg.norm(proj.reshape(-1, 2) - img[inlier_idx], axis=1)
    reproj_error = float(np.mean(reproj)) if reproj.size else float("nan")
    (rot, _) = cv2.Rodrigues(rvec)
    candidate = np.eye(4, dtype=np.float32)
    candidate[:3, :3] = rot.astype(np.float32)
    candidate[:3, 3] = tvec.reshape(3).astype(np.float32)
    (rot_deg, trans_norm) = _pose_delta_stats(current_np, candidate)
    accepted = (
        bool(np.isfinite(candidate).all())
        and reproj_error <= 10.0
        and (rot_deg <= 45.0)
        and (trans_norm <= 5.0)
    )
    out = (
        torch.from_numpy(candidate).to(device=current_w2c.device, dtype=current_w2c.dtype)
        if accepted
        else current_w2c
    )
    return (
        out,
        {
            "accepted": accepted,
            "reason": "accepted" if accepted else "pose_gate_rejected",
            "num_matches": n_match,
            "num_valid_3d": int(obj.shape[0]),
            "num_inliers": int(len(inlier_idx)),
            "inlier_ratio": float(len(inlier_idx) / max(1, obj.shape[0])),
            "reproj_error": reproj_error,
            "rot_deg": rot_deg,
            "trans_norm": trans_norm,
        },
    )


def _finite_mean(values: list[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def _stats_to_tensors(stats: dict[str, Any], ref: torch.Tensor) -> dict[str, Any]:
    out = dict(stats)
    for key, value in list(out.items()):
        if isinstance(value, (float, int)):
            out[key] = torch.tensor(float(value), device=ref.device, dtype=ref.dtype)
    return out


@torch.no_grad()
def refine_tgt_pose_match_ba(
    *,
    gaussians,
    target_extr: torch.Tensor,
    target_intr: torch.Tensor,
    target_rgb: torch.Tensor,
    h: int,
    w: int,
    matcher: XFeatMatcher,
) -> MatchBAOutput:
    target_extr_cur = as_homogeneous(target_extr.detach()).reshape_as(target_extr)
    target_view_count = int(target_extr_cur.shape[1])
    target_intr_flat = target_intr.detach().reshape(-1, 3, 3)
    target_rgb_flat = target_rgb.detach().reshape(-1, *target_rgb.shape[-3:])
    records: list[dict[str, Any]] = []
    for it in range(2):
        (render_rgb, render_depth) = _render_rgbd(
            gaussians=gaussians,
            cameras=target_extr_cur,
            intrinsics=target_intr.detach(),
            output_h=h,
            output_w=w,
        )
        render_rgb_flat = render_rgb.reshape(-1, *render_rgb.shape[-3:])
        render_depth_flat = render_depth.reshape(-1, *render_depth.shape[-2:])
        target_extr_flat = target_extr_cur.reshape(-1, 4, 4)
        next_extr = target_extr_flat.clone()
        for view_idx in range(int(target_extr_flat.shape[0])):
            (mk0, mk1) = matcher.match(render_rgb_flat[view_idx], target_rgb_flat[view_idx])
            matcher_status = str(getattr(matcher, "last_status", "ok"))
            (refined, rec) = _solve_pnp(
                render_xy=mk0,
                target_xy=mk1,
                depth=render_depth_flat[view_idx],
                k_pix=target_intr_flat[view_idx].detach().float().cpu().numpy(),
                current_w2c=target_extr_flat[view_idx],
            )
            next_extr[view_idx] = refined
            rec["iter"] = int(it + 1)
            rec["view_idx"] = int(view_idx)
            rec["matcher_status"] = matcher_status
            records.append(rec)
        target_extr_cur = next_extr.reshape_as(target_extr_cur).detach()
    accepted = [r for r in records if bool(r.get("accepted", False))]
    empty_feature = [r for r in records if str(r.get("matcher_status", "")) == "empty_features"]
    empty_output = [r for r in records if str(r.get("matcher_status", "")) == "empty_output"]
    too_few = [r for r in records if str(r.get("reason", "")) == "too_few_matches"]
    stats = {
        "applied": True,
        "match_iters": 2,
        "matcher_top_k": int(getattr(matcher, "top_k", 0)),
        "matcher_min_cossim": float(getattr(matcher, "min_cossim", -1.0)),
        "target_views": target_view_count,
        "render_chunk_size": 1,
        "render_calls": 2 * target_view_count,
        "rng_seed": -1,
        "accept_rate": float(len(accepted) / max(1, len(records))),
        "rejected_views": int(len(records) - len(accepted)),
        "too_few_match_views": int(len(too_few)),
        "empty_feature_views": int(len(empty_feature)),
        "empty_output_views": int(len(empty_output)),
        "inlier_mean": _finite_mean([r.get("num_inliers", float("nan")) for r in accepted]),
        "inlier_ratio_mean": _finite_mean([r.get("inlier_ratio", float("nan")) for r in accepted]),
        "reproj_error_mean": _finite_mean([r.get("reproj_error", float("nan")) for r in accepted]),
        "rot_deg_mean": _finite_mean([r.get("rot_deg", float("nan")) for r in accepted]),
        "trans_norm_mean": _finite_mean([r.get("trans_norm", float("nan")) for r in accepted]),
    }
    return MatchBAOutput(
        target_extr=target_extr_cur.to(dtype=target_extr.dtype),
        stats=_stats_to_tensors(stats, target_extr),
    )
