"""Small geometry routines shared by inference and evaluation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares


# Focal estimation is adapted from Microsoft MoGe (MIT); see licenses/README.md
# and licenses/MOGE-LICENSE.txt. Helpers are consolidated and variables renamed.
def _normalized_view_plane(width: int, height: int, *, dtype, device) -> torch.Tensor:
    aspect = width / height
    span_x = aspect / (1.0 + aspect**2) ** 0.5
    span_y = 1.0 / (1.0 + aspect**2) ** 0.5
    u = torch.linspace(
        -span_x * (width - 1) / width,
        span_x * (width - 1) / width,
        width,
        dtype=dtype,
        device=device,
    )
    v = torch.linspace(
        -span_y * (height - 1) / height,
        span_y * (height - 1) / height,
        height,
        dtype=dtype,
        device=device,
    )
    u, v = torch.meshgrid(u, v, indexing="xy")
    return torch.stack([u, v], dim=-1)


def _solve_focal_shift(uv: np.ndarray, xyz: np.ndarray) -> tuple[np.float32, float]:
    uv = uv.reshape(-1, 2)
    xy = xyz[..., :2].reshape(-1, 2)
    z = xyz[..., 2].reshape(-1)

    def residual(shift: np.ndarray) -> np.ndarray:
        projected = xy / (z + shift)[:, None]
        focal = (projected * uv).sum() / np.square(projected).sum()
        return (focal * projected - uv).ravel()

    shift = least_squares(residual, x0=0, ftol=1e-3, method="lm")["x"].squeeze()
    projected = xy / (z + shift)[:, None]
    focal = (projected * uv).sum() / np.square(projected).sum()
    return shift.astype(np.float32), focal


def _solve_shift(uv: np.ndarray, xyz: np.ndarray, focal: float) -> np.float32:
    uv = uv.reshape(-1, 2)
    xy = xyz[..., :2].reshape(-1, 2)
    z = xyz[..., 2].reshape(-1)

    def residual(shift: np.ndarray) -> np.ndarray:
        return (focal * xy / (z + shift)[:, None] - uv).ravel()

    return least_squares(residual, x0=0, ftol=1e-3, method="lm")["x"].squeeze().astype(np.float32)


def recover_focal_shift(
    points: torch.Tensor,
    mask: torch.Tensor | None = None,
    focal: torch.Tensor | None = None,
    downsample_size: tuple[int, int] = (64, 64),
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = points.shape
    height, width = int(shape[-3]), int(shape[-2])
    points = points.reshape(-1, *shape[-3:])
    mask = None if mask is None else mask.reshape(-1, *shape[-3:-1])
    focal = None if focal is None else focal.reshape(-1)
    uv = _normalized_view_plane(width, height, dtype=points.dtype, device=points.device)
    points_low = F.interpolate(points.permute(0, 3, 1, 2), downsample_size, mode="nearest").permute(
        0, 2, 3, 1
    )
    uv_low = F.interpolate(uv[None].permute(0, 3, 1, 2), downsample_size, mode="nearest")[
        0
    ].permute(1, 2, 0)
    mask_low = None
    if mask is not None:
        mask_low = (
            F.interpolate(mask.float().unsqueeze(1), downsample_size, mode="nearest")
            .squeeze(1)
            .bool()
        )
    uv_numpy = uv_low.cpu().numpy()
    points_numpy = points_low.detach().cpu().numpy()
    focal_numpy = None if focal is None else focal.cpu().numpy()
    mask_numpy = None if mask_low is None else mask_low.cpu().numpy()
    shifts, focals = [], []
    for index in range(int(points.shape[0])):
        xyz = points_numpy[index] if mask_numpy is None else points_numpy[index][mask_numpy[index]]
        uv_index = uv_numpy if mask_numpy is None else uv_numpy[mask_numpy[index]]
        if uv_index.shape[0] < 2:
            shifts.append(0.0)
            focals.append(1.0)
        elif focal_numpy is None:
            shift, solved_focal = _solve_focal_shift(uv_index, xyz)
            shifts.append(float(shift))
            focals.append(float(solved_focal))
        else:
            shifts.append(float(_solve_shift(uv_index, xyz, focal_numpy[index])))
    shift_tensor = torch.tensor(shifts, device=points.device, dtype=points.dtype).reshape(
        shape[:-3]
    )
    focal_tensor = (
        torch.tensor(focals, device=points.device, dtype=points.dtype).reshape(shape[:-3])
        if focal is None
        else focal.reshape(shape[:-3])
    )
    return focal_tensor, shift_tensor
