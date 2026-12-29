"""Evaluate one scene with ground-truth, estimated or refined source cameras."""

import math
import time

import torch
import torch.nn.functional as F
from depth_anything_3.specs import Gaussians
from hifinvs.datasets.dl3dv.dataset import load_views
from hifinvs.rendering.renderer import render_views

from .alignment import align_cameras
from .metrics.image import compute_metrics_torch
from .metrics.pose import align_to_first_camera, compute_pose, se3_to_relative_pose_error
from .results import METRICS, save
from .target_pose.epa import refine_render_view_pose_detached


@torch.no_grad()
def pose_metrics(predicted, guide):
    (predicted, guide) = (predicted[0].float().cpu(), guide[0].float().cpu())
    values = compute_pose(predicted, guide)
    (rotation, translation) = se3_to_relative_pose_error(
        align_to_first_camera(predicted), align_to_first_camera(guide), len(predicted)
    )
    return {
        "auc3": float(values.auc03),
        "auc5": float(values.auc05),
        "auc15": float(values.auc15),
        "auc30": float(values.auc30),
        "rot_deg": float(rotation.mean()),
        "trans_dir_deg": float(translation.mean()),
        "pair_count": int(rotation.numel()),
    }


def metric_resize(rgb, final):
    rgb = rgb.float().clamp(0, 1)
    return F.interpolate(
        rgb, size=(final[1], final[0]), mode="bicubic", align_corners=False, antialias=True
    ).clamp(0, 1)


def evaluate_scene(model, lpips_metric, matcher, sample, row, modes, data_root, resolution, path):
    started = time.monotonic()
    (source, target) = load_views(data_root, sample, resolution, model.device)
    encoding = model.encode(source.rgb)
    (source_pose, target_pose) = align_cameras(encoding.predicted_w2c, source.w2c, target.w2c)
    (w, h) = row["protocol"]["infer_wh"]
    for mode in modes:
        if mode in row["modes"]:
            continue
        print(f"[mode-start] {sample['scene']} {mode}", flush=True)
        if mode == "gt":
            reconstruction = model.reconstruct_posed(encoding, source_pose, source.intrinsics)
            (intrinsics, pose) = (target.intrinsics, None)
        else:
            reconstruction = (
                model.reconstruct_posed(
                    encoding, encoding.predicted_w2c, encoding.predicted_intrinsics
                )
                if mode == "before"
                else model.reconstruct_unposed(encoding)
            )
            intrinsics = reconstruction.source_intrinsics[:, :1].expand(-1, 8, -1, -1)
            pose = pose_metrics(reconstruction.source_w2c, source_pose)
        query = target_pose
        stats = {}
        if mode != "gt":
            print("[target-pose-start] MatchBA=2 EPA=100", flush=True)
            # Clone outside inference_mode so target-pose autograd can save these tensors.
            frozen = Gaussians(
                **{
                    key: getattr(reconstruction.gaussians, key).detach().clone().float()
                    for key in ("means", "scales", "rotations", "harmonics", "opacities")
                }
            )
            refined = refine_render_view_pose_detached(
                gaussians=frozen,
                target_extr=query.detach().clone(),
                target_intr=intrinsics.detach().clone(),
                target_rgb=target.rgb[None].detach().clone(),
                h=h,
                w=w,
                matcher=matcher,
            )
            query = refined.target_extr
            if not torch.isfinite(query).all():
                raise RuntimeError("EPA produced nonfinite cameras")
            stats = {
                k: None if isinstance(v, float) and (not math.isfinite(v)) else v
                for (k, v) in refined.stats.items()
            }
            del frozen, refined
            print("[target-pose-complete]", flush=True)
        with torch.inference_mode():
            (rgb, _) = render_views(reconstruction.gaussians, query, intrinsics, h, w, mode="RGB")
            nvs = compute_metrics_torch(
                target.truth, metric_resize(rgb[0], row["protocol"]["metric_wh"]), lpips_metric
            )
        if len(nvs["per_view"]) != 8 or not all(
            (math.isfinite(v[k]) for v in nvs["per_view"] for k in METRICS)
        ):
            raise RuntimeError("Invalid target-view metrics")
        row["modes"][mode] = {"nvs": nvs, "pose": pose, "epa_stats": stats}
        save(path, row)
        print("[mode-complete]", mode, {k: nvs[k + "_mean"] for k in METRICS}, flush=True)
        del reconstruction
    row["elapsed_s"] = time.monotonic() - started
    save(path, row)
    print("[scene-complete]", sample["scene"], row["elapsed_s"], flush=True)
