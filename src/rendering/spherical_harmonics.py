from math import isqrt

import torch
import torch.nn.functional as F

_SH_C0 = 0.2820947917738781


def _eval_sh_bases(basis_dim: int, directions: torch.Tensor) -> torch.Tensor:
    bases = torch.empty(
        (*directions.shape[:-1], basis_dim),
        dtype=directions.dtype,
        device=directions.device,
    )
    bases[..., 0] = _SH_C0
    if basis_dim <= 1:
        return bases
    x, y, z = directions.unbind(-1)
    coefficient = -0.48860251190292
    bases[..., 2] = -coefficient * z
    bases[..., 3] = coefficient * x
    bases[..., 1] = coefficient * y
    if basis_dim <= 4:
        return bases
    z2 = z * z
    coefficient = -1.092548430592079 * z
    bases[..., 6] = 0.9461746957575601 * z2 - 0.3153915652525201
    bases[..., 7] = coefficient * x
    bases[..., 5] = coefficient * y
    bases[..., 8] = 0.5462742152960395 * (x * x - y * y)
    bases[..., 4] = 0.5462742152960395 * (2 * x * y)
    return bases


def _opacity_for_view(
    means: torch.Tensor,
    camera_center: torch.Tensor,
    coefficients: torch.Tensor,
) -> torch.Tensor:
    basis_dim = int(coefficients.shape[-2])
    degree = isqrt(basis_dim) - 1
    if degree != 2 or (degree + 1) ** 2 != basis_dim:
        raise ValueError(
            f"HiFiNVS renderer requires opacity SH degree 2, got {basis_dim} coefficients"
        )
    directions = F.normalize((means - camera_center).float(), p=2, dim=-1)
    bases = _eval_sh_bases(basis_dim, directions)
    logits = (bases[..., None] * coefficients.float()).sum(dim=-2)
    return logits.sigmoid().squeeze(-1)
