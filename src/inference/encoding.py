from contextlib import nullcontext

import torch
from depth_anything_3.utils.geometry import as_homogeneous

from ..types import SourceEncoding


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _shared_intrinsics(predicted: torch.Tensor) -> torch.Tensor:
    """Geometric-mean focal and mean principal point, repeated across views."""
    k = predicted.float()
    shared = k.new_zeros((int(k.shape[0]), 3, 3))
    shared[..., 0, 0] = torch.exp(torch.log(k[..., 0, 0].clamp_min(1e-6)).mean(dim=1))
    shared[..., 1, 1] = torch.exp(torch.log(k[..., 1, 1].clamp_min(1e-6)).mean(dim=1))
    shared[..., 0, 2] = k[..., 0, 2].mean(dim=1)
    shared[..., 1, 2] = k[..., 1, 2].mean(dim=1)
    shared[..., 2, 2] = 1.0
    return shared[:, None].expand(-1, int(k.shape[1]), -1, -1).contiguous()


@torch.inference_mode()
def encode_sources(core, device, source_rgb: torch.Tensor) -> SourceEncoding:
    """Run the frozen backbone once for an ordered source-view tensor."""
    if source_rgb.ndim != 4 or int(source_rgb.shape[1]) != 3:
        raise ValueError(f"Expected source RGB [V,3,H,W], got {tuple(source_rgb.shape)}")
    source_rgb = source_rgb.to(device=device)
    h, w = int(source_rgb.shape[-2]), int(source_rgb.shape[-1])

    with _autocast(device):
        x_source, prediction, features = core.forward_backbone(source_rgb.unsqueeze(0))
        source_w2c = as_homogeneous(prediction.extrinsics).float()
        source_k = _shared_intrinsics(prediction.intrinsics)
        depth = prediction.depth
        depth_context = core.depth_context(features, depth, h, w)
    return SourceEncoding(
        source_rgb=source_rgb,
        x_source=x_source,
        features=features,
        depth=depth,
        depth_context=depth_context,
        predicted_w2c=source_w2c,
        predicted_intrinsics=source_k,
        image_size=(w, h),
    )
