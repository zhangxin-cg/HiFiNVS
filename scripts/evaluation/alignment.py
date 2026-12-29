"""Fit the scene gauge using source cameras only, including for GT-pose runs."""

import numpy as np
import torch
from depth_anything_3.utils.pose_align import align_poses_umeyama, apply_umeyama_alignment_to_ext


def align_cameras(predicted, source_gt, target_gt):
    pred = predicted[0].detach().cpu().numpy()
    source = source_gt[0].cpu().numpy()
    target = target_gt[0].cpu().numpy()
    rotation, translation, scale = align_poses_umeyama(
        pred, source, ransac=True, ransac_max_iters=10, return_aligned=False, random_state=42
    )
    return tuple(
        torch.from_numpy(
            apply_umeyama_alignment_to_ext(rotation, translation, scale, x).astype(np.float32)
        ).to(predicted.device)[None]
        for x in (source, target)
    )
