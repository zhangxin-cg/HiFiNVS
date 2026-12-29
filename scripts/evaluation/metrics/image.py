"""The fixed FP32 PSNR, valid-window SSIM and VGG-LPIPS protocol."""

import torch
import torch.nn.functional as F


def psnr_torch(gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    gt = gt.float().clamp(0.0, 1.0)
    pred = pred.float().clamp(0.0, 1.0)
    mse = (gt - pred).square().flatten(1).mean(dim=1).clamp_min(1e-8)
    return -10.0 * torch.log10(mse)


def ssim_torch(gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    gt = gt.float().clamp(0.0, 1.0)
    pred = pred.float().clamp(0.0, 1.0)
    c = int(gt.shape[1])
    ksize = 11
    sigma = 1.5
    coords = torch.arange(ksize, dtype=torch.float32, device=gt.device) - ksize // 2
    g = torch.exp(-(coords**2) / (2 * sigma * sigma))
    g = g / g.sum()
    kernel = torch.outer(g, g).view(1, 1, ksize, ksize).repeat(c, 1, 1, 1)
    mu_x = F.conv2d(pred, kernel, padding=0, groups=c)
    mu_y = F.conv2d(gt, kernel, padding=0, groups=c)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    covariance_norm = float(ksize * ksize) / float(ksize * ksize - 1)
    sigma_x2 = covariance_norm * (F.conv2d(pred * pred, kernel, padding=0, groups=c) - mu_x2)
    sigma_y2 = covariance_norm * (F.conv2d(gt * gt, kernel, padding=0, groups=c) - mu_y2)
    sigma_xy = covariance_norm * (F.conv2d(pred * gt, kernel, padding=0, groups=c) - mu_xy)
    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2) + 1e-8
    )
    return ssim_map.flatten(1).mean(dim=1)


def compute_metrics_torch(gt: torch.Tensor, pred: torch.Tensor, lpips_fn) -> dict:
    if gt.shape != pred.shape:
        raise ValueError(f"Metric shape mismatch: gt={tuple(gt.shape)} pred={tuple(pred.shape)}")
    gt = gt.float().clamp(0.0, 1.0)
    pred = pred.float().clamp(0.0, 1.0)
    psnr_v = psnr_torch(gt, pred)
    ssim_v = ssim_torch(gt, pred)
    with torch.inference_mode(), torch.autocast(device_type=gt.device.type, enabled=False):
        lpips_v = lpips_fn(pred * 2.0 - 1.0, gt * 2.0 - 1.0).flatten()
    per_view = []
    for i in range(int(gt.shape[0])):
        per_view.append(
            {
                "view_idx": int(i),
                "psnr": float(psnr_v[i].detach().cpu().item()),
                "ssim": float(ssim_v[i].detach().cpu().item()),
                "lpips": float(lpips_v[i].detach().cpu().item()),
            }
        )
    return {
        "psnr_mean": float(psnr_v.mean().detach().cpu().item()),
        "ssim_mean": float(ssim_v.mean().detach().cpu().item()),
        "lpips_mean": float(lpips_v.mean().detach().cpu().item()),
        "per_view": per_view,
    }
