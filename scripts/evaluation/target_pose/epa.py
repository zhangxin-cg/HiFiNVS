from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from depth_anything_3.utils.geometry import as_homogeneous
from hifinvs.rendering.renderer import render_views as _render_rgbd

from .matchba import refine_tgt_pose_match_ba
from .xfeat import XFeatMatcher


@dataclass
class RenderViewBAResult:
    target_extr: torch.Tensor
    stats: dict[str, Any]


def _as_batched_views(x: torch.Tensor, unbatched_ndim: int) -> tuple[torch.Tensor, bool]:
    if x.ndim == unbatched_ndim:
        return (x.unsqueeze(0), True)
    if x.ndim != unbatched_ndim + 1:
        raise ValueError(
            f"Expected tensor ndim {unbatched_ndim} or {unbatched_ndim + 1}, got {x.ndim}."
        )
    return (x, False)


def _tensor_psnr(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    err = (pred.float().clamp(0.0, 1.0) - gt.float().clamp(0.0, 1.0)).square()
    if err.ndim == 5:
        mse = err.mean(dim=(2, 3, 4))
    elif err.ndim == 4:
        mse = err.mean(dim=(1, 2, 3))
    else:
        mse = err.reshape(1, -1).mean(dim=1)
    return (-10.0 * torch.log10(mse.clamp_min(1e-08))).mean()


def _skew(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[..., 0])
    return torch.stack(
        (z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z), dim=-1
    ).reshape(*v.shape[:-1], 3, 3)


def _se3_exp(delta: torch.Tensor) -> torch.Tensor:
    rho = delta[..., :3]
    theta = delta[..., 3:]
    w = _skew(theta)
    w2 = w @ w
    angle = torch.linalg.norm(theta, dim=-1, keepdim=True).clamp_min(1e-08)
    angle2 = angle * angle
    small = angle < 0.0001
    a = torch.where(small, 1.0 - angle2 / 6.0 + angle2 * angle2 / 120.0, torch.sin(angle) / angle)
    b = torch.where(
        small, 0.5 - angle2 / 24.0 + angle2 * angle2 / 720.0, (1.0 - torch.cos(angle)) / angle2
    )
    c = torch.where(
        small,
        1.0 / 6.0 - angle2 / 120.0 + angle2 * angle2 / 5040.0,
        (angle - torch.sin(angle)) / (angle2 * angle),
    )
    eye = torch.eye(3, device=delta.device, dtype=delta.dtype).expand(delta.shape[0], 3, 3)
    r = eye + a[..., None] * w + b[..., None] * w2
    v = eye + b[..., None] * w + c[..., None] * w2
    t = (v @ rho[..., None]).squeeze(-1)
    upper = torch.cat([r, t[..., None]], dim=-1)
    bottom = delta.new_tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 4).expand(delta.shape[0], 1, 4)
    return torch.cat([upper, bottom], dim=-2)


def _apply_delta(
    target_w2c: torch.Tensor, trans_delta: torch.Tensor, rot_delta: torch.Tensor
) -> torch.Tensor:
    return _se3_exp(torch.cat([trans_delta, rot_delta], dim=-1)) @ target_w2c


def _pose_stats(init_w2c: torch.Tensor, final_w2c: torch.Tensor) -> dict[str, float]:
    rel = final_w2c @ torch.linalg.inv(init_w2c)
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    angle = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))
    trans = torch.linalg.norm(rel[..., :3, 3], dim=-1)
    return {
        "rot_deg_mean": float(torch.rad2deg(angle).mean().item()),
        "rot_deg_max": float(torch.rad2deg(angle).max().item()),
        "trans_norm_mean": float(trans.mean().item()),
        "trans_norm_max": float(trans.max().item()),
    }


def _grad_norm(*params: torch.Tensor) -> float:
    grads = [p.grad.detach().reshape(-1) for p in params if p.grad is not None]
    if not grads:
        return 0.0
    g = torch.cat(grads)
    return (
        float(torch.linalg.norm(g).item()) if bool(torch.isfinite(g).all().item()) else float("nan")
    )


def _float_stats(stats: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in stats.items():
        if torch.is_tensor(value):
            out[key] = (
                float(value.detach().float().mean().item()) if value.numel() else float("nan")
            )
        elif isinstance(value, (bool, str)):
            out[key] = value
        elif isinstance(value, (float, int)):
            out[key] = float(value)
    return out


def _gaussian_fingerprint(gaussians) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in ("means", "scales", "rotations", "harmonics", "opacities"):
        value = getattr(gaussians, name, None)
        if torch.is_tensor(value):
            x = value.detach().float()
            out[f"{name}_sum"] = float(x.sum().item())
            out[f"{name}_abs_mean"] = float(x.abs().mean().item())
    return out


def _fingerprint_changed(before: dict[str, float], after: dict[str, float]) -> bool:
    for key, value in before.items():
        if abs(after.get(key, 0.0) - value) > 1e-06 * max(1.0, abs(value)):
            return True
    return False


def _render_psnr(
    *,
    gaussians,
    target_extr: torch.Tensor,
    target_intr: torch.Tensor,
    target_rgb: torch.Tensor,
    h: int,
    w: int,
) -> float:
    with torch.no_grad():
        (rgb, _) = _render_rgbd(
            gaussians=gaussians, cameras=target_extr, intrinsics=target_intr, output_h=h, output_w=w
        )
    return float(_tensor_psnr(rgb, target_rgb).item())


def _run_render_ba(
    *,
    gaussians,
    target_extr: torch.Tensor,
    target_intr: torch.Tensor,
    target_rgb: torch.Tensor,
    h: int,
    w: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    target_w2c = as_homogeneous(target_extr.detach()).reshape(-1, 4, 4).float()
    init_w2c = target_w2c.detach().clone()
    target_flat = target_rgb.detach().reshape(-1, *target_rgb.shape[-3:]).float()
    trans_delta = torch.zeros(
        (target_w2c.shape[0], 3), device=target_w2c.device, dtype=torch.float32, requires_grad=True
    )
    rot_delta = torch.zeros(
        (target_w2c.shape[0], 3), device=target_w2c.device, dtype=torch.float32, requires_grad=True
    )
    opt = torch.optim.Adam(
        [
            {"params": [rot_delta], "lr": 1e-4},
            {"params": [trans_delta], "lr": 1e-4},
        ]
    )
    loss_start = loss_end = psnr_start = grad_start = grad_end = float("nan")
    best_psnr = float("-inf")
    best_step = -1
    # Optimize target poses only; Gaussian attributes and intrinsics stay fixed.
    for step in range(100):
        opt.zero_grad(set_to_none=True)
        trial = _apply_delta(target_w2c, trans_delta, rot_delta).reshape_as(target_extr)
        (rgb, _) = _render_rgbd(
            gaussians=gaussians,
            cameras=trial,
            intrinsics=target_intr.detach(),
            output_h=h,
            output_w=w,
        )
        rgb_flat = rgb.reshape(-1, *rgb.shape[-3:])
        loss = rgb_flat.new_tensor(0.0)
        loss = loss + 1.0 * F.mse_loss(rgb_flat.clamp(0.0, 1.0), target_flat)
        psnr = _tensor_psnr(rgb_flat, target_flat)
        psnr_value = float(psnr.detach().item())
        if psnr_value > best_psnr:
            best_psnr = psnr_value
            best_step = int(step)
        loss.backward()
        grad = _grad_norm(trans_delta, rot_delta)
        opt.step()
        with torch.no_grad():
            target_w2c = _apply_delta(target_w2c, trans_delta, rot_delta).detach()
            trans_delta.zero_()
            rot_delta.zero_()
        if step == 0:
            loss_start = float(loss.detach().item())
            psnr_start = float(psnr.detach().item())
            grad_start = grad
        loss_end = float(loss.detach().item())
        grad_end = grad
    with torch.no_grad():
        final = target_w2c.reshape_as(target_extr).to(dtype=target_extr.dtype)
        final_psnr = _render_psnr(
            gaussians=gaussians,
            target_extr=final,
            target_intr=target_intr,
            target_rgb=target_rgb,
            h=h,
            w=w,
        )
        if final_psnr > best_psnr:
            best_psnr = final_psnr
            best_step = 100
    stats = {
        "render_ba_iters": 100,
        "render_ba_loss_start": loss_start,
        "render_ba_loss_end": loss_end,
        "render_ba_psnr_start": psnr_start,
        "render_ba_psnr_end": final_psnr,
        "render_ba_psnr_best": best_psnr,
        "render_ba_best_step": int(best_step),
        "render_ba_kept_best": False,
        "render_ba_dlt_psnr": final_psnr - psnr_start,
        "render_ba_grad_norm_start": grad_start,
        "render_ba_grad_norm_end": grad_end,
    }
    stats.update(
        {f"render_ba_pose_delta_{k}": v for (k, v) in _pose_stats(init_w2c, target_w2c).items()}
    )
    return (final.detach(), stats)


def refine_render_view_pose_detached(
    *,
    gaussians,
    target_extr: torch.Tensor,
    target_intr: torch.Tensor,
    target_rgb: torch.Tensor,
    h: int,
    w: int,
    matcher: XFeatMatcher,
) -> RenderViewBAResult:
    (target_extr_b, squeeze_extr) = _as_batched_views(as_homogeneous(target_extr.detach()), 3)
    (target_intr_b, _) = _as_batched_views(target_intr.detach(), 3)
    (target_rgb_b, _) = _as_batched_views(target_rgb.detach().float(), 4)
    before_fp = _gaussian_fingerprint(gaussians)
    psnr_before = _render_psnr(
        gaussians=gaussians,
        target_extr=target_extr_b,
        target_intr=target_intr_b,
        target_rgb=target_rgb_b,
        h=h,
        w=w,
    )
    match = refine_tgt_pose_match_ba(
        gaussians=gaussians,
        target_extr=target_extr_b,
        target_intr=target_intr_b,
        target_rgb=target_rgb_b,
        h=h,
        w=w,
        matcher=matcher,
    )
    match_extr = match.target_extr.detach()
    match_stats = _float_stats(match.stats or {})
    match_psnr = _render_psnr(
        gaussians=gaussians,
        target_extr=match_extr,
        target_intr=target_intr_b,
        target_rgb=target_rgb_b,
        h=h,
        w=w,
    )
    (final_extr, render_ba_stats) = _run_render_ba(
        gaussians=gaussians,
        target_extr=match_extr,
        target_intr=target_intr_b,
        target_rgb=target_rgb_b,
        h=h,
        w=w,
    )
    psnr_after = _render_psnr(
        gaussians=gaussians,
        target_extr=final_extr,
        target_intr=target_intr_b,
        target_rgb=target_rgb_b,
        h=h,
        w=w,
    )
    after_fp = _gaussian_fingerprint(gaussians)
    stats: dict[str, Any] = {
        "ba_enabled": True,
        "match_iters": int(2),
        "render_ba_iters": 100,
        "psnr_before": psnr_before,
        "psnr_after": psnr_after,
        "dlt_psnr": psnr_after - psnr_before,
        "match_psnr": match_psnr,
        "match_dlt_psnr": match_psnr - psnr_before,
        "match_accept_rate": float(match_stats.get("accept_rate", float("nan"))),
        "match_reproj_error_mean": float(match_stats.get("reproj_error_mean", float("nan"))),
        "gaussian_fingerprint_changed": _fingerprint_changed(before_fp, after_fp),
    }
    stats.update({f"match_{k}": v for (k, v) in match_stats.items() if k not in stats})
    stats.update(render_ba_stats)
    if bool(stats["gaussian_fingerprint_changed"]):
        raise RuntimeError("Detached render-view BA changed Gaussian tensors.")
    out_extr = final_extr.detach()
    if squeeze_extr:
        out_extr = out_extr.squeeze(0)
    return RenderViewBAResult(target_extr=out_extr.to(dtype=target_extr.dtype), stats=stats)
