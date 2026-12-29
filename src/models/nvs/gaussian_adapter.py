"""Fixed stride-1, log-depth, 3DGS Opacity-SH2 adapter."""

from __future__ import annotations

import torch
from depth_anything_3.model.gs_adapter import GaussianAdapter
from depth_anything_3.model.utils.transform import (
    cam_quat_xyzw_to_world_quat_wxyz,
)
from depth_anything_3.specs import Gaussians
from depth_anything_3.utils.geometry import (
    affine_inverse,
    sample_image_grid,
)
from depth_anything_3.utils.sh_helpers import rotate_sh
from einops import rearrange, repeat

from ...geometry.rays import compact_world_rays as get_world_rays


class DepthFusionOpacitySHAdapter(GaussianAdapter):
    """Convert the fixed decoder attributes into world-space Gaussians."""

    def __init__(
        self,
        *,
        sh_degree: int,
        log_depth_residual_limit: float,
        gaussian_scale_min: float = 1e-5,
        gaussian_scale_max: float = 30.0,
    ) -> None:
        if int(sh_degree) != 2:
            raise ValueError("HiFiNVS adapter requires color SH degree 2")
        self.log_depth_residual_limit = float(log_depth_residual_limit)
        super().__init__(
            sh_degree=2,
            pred_color=False,
            pred_offset_depth=False,
            pred_offset_xy=False,
            gaussian_scale_min=gaussian_scale_min,
            gaussian_scale_max=gaussian_scale_max,
        )

    def bounded_log_depth(self, raw: torch.Tensor) -> torch.Tensor:
        limit = self.log_depth_residual_limit
        return torch.tanh(raw.float() / limit) * limit

    @staticmethod
    def _safe_normalize_quat_xyzw(rotations: torch.Tensor, eps: float) -> torch.Tensor:
        rotation = torch.nan_to_num(rotations.float(), nan=0.0, posinf=0.0, neginf=0.0)
        norm = rotation.norm(dim=-1, keepdim=True)
        identity = torch.zeros_like(rotation)
        identity[..., 3] = 1.0
        return torch.where(
            norm > float(eps),
            rotation / norm.clamp_min(float(eps)),
            identity,
        ).to(dtype=rotations.dtype)

    def _decode_scales(
        self,
        raw_scales: torch.Tensor,
        depth_z: torch.Tensor,
        intrinsics_normalized: torch.Tensor,
        image_shape: tuple[int, int],
    ) -> torch.Tensor:
        image_h, image_w = image_shape
        scales = (
            self.gaussian_scale_min
            + (self.gaussian_scale_max - self.gaussian_scale_min) * raw_scales.float().sigmoid()
        )
        pixel_size = raw_scales.new_tensor(
            [1.0 / float(image_w), 1.0 / float(image_h)],
            dtype=torch.float32,
        )
        multiplier = self.get_scale_multiplier(intrinsics_normalized.float(), pixel_size)
        return scales * depth_z[..., None] * multiplier[..., None, None, None]

    def forward(
        self,
        *,
        extrinsics: torch.Tensor,
        intrinsics: torch.Tensor,
        depths: torch.Tensor,
        opacities: torch.Tensor,
        raw_gaussians: torch.Tensor,
        depth_log_residual: torch.Tensor,
        image_shape: tuple[int, int],
        eps: float = 1e-8,
    ) -> Gaussians:
        image_h, image_w = int(image_shape[0]), int(image_shape[1])
        if raw_gaussians.ndim != 5:
            raise ValueError(f"Expected raw GS [B,V,H,W,C], got {tuple(raw_gaussians.shape)}")
        batch, views, grid_h, grid_w, channels = raw_gaussians.shape
        if (grid_h, grid_w) != (image_h, image_w):
            raise ValueError("HiFiNVS adapter requires one Gaussian per pixel")
        if int(channels) != self.d_in:
            raise ValueError(f"Expected {self.d_in} raw GS channels, got {channels}")
        if tuple(depths.shape) != (
            batch,
            views,
            image_h,
            image_w,
        ):
            raise ValueError(f"Unexpected depth shape {tuple(depths.shape)}")
        if tuple(opacities.shape) != (
            batch,
            views,
            image_h,
            image_w,
            9,
            1,
        ):
            raise ValueError(f"Unexpected opacity shape {tuple(opacities.shape)}")
        if tuple(depth_log_residual.shape) != (
            batch,
            views,
            image_h,
            image_w,
        ):
            raise ValueError(f"Unexpected depth residual shape {tuple(depth_log_residual.shape)}")

        raw = torch.nan_to_num(raw_gaussians.float(), nan=0.0, posinf=0.0, neginf=0.0)
        raw_scales = raw[..., :3]
        raw_rotations = raw[..., 3:7]
        raw_sh = raw[..., 7:]
        if int(raw_sh.shape[-1]) != 3 * self.d_sh:
            raise RuntimeError("HiFiNVS GS attribute layout is inconsistent")

        extrinsics = extrinsics.float()
        intrinsics = intrinsics.float()
        camera_to_world = affine_inverse(extrinsics)
        camera_to_world_attributes = camera_to_world.detach()
        intrinsics_normalized = intrinsics.detach()
        intrinsics_normalized = intrinsics_normalized / intrinsics_normalized.new_tensor(
            [float(image_w), float(image_h), 1.0]
        ).view(1, 1, 3, 1)
        coordinates, _ = sample_image_grid((image_h, image_w), device=raw.device)
        coordinates = coordinates.view(1, 1, image_h, image_w, 2).expand(batch, views, -1, -1, -1)
        depth_z = depths.float() * self.bounded_log_depth(depth_log_residual).exp()

        origins, directions = get_world_rays(
            coordinates,
            repeat(
                camera_to_world,
                "b v i j -> b v h w i j",
                h=image_h,
                w=image_w,
            ),
            repeat(
                intrinsics_normalized,
                "b v i j -> b v h w i j",
                h=image_h,
                w=image_w,
            ),
        )
        camera_forward = repeat(
            camera_to_world[..., :3, 2],
            "b v c -> b v h w c",
            h=image_h,
            w=image_w,
        )
        cosine = (directions * camera_forward).sum(dim=-1).abs().clamp_min(1e-6)
        means = origins + directions * (depth_z / cosine)[..., None]
        scales = self._decode_scales(
            raw_scales,
            depth_z,
            intrinsics_normalized,
            (image_h, image_w),
        )

        rotations = self._safe_normalize_quat_xyzw(raw_rotations, eps=eps)
        rotations_world = cam_quat_xyzw_to_world_quat_wxyz(
            rearrange(rotations.float(), "b v h w c -> b (v h w) c"),
            repeat(
                camera_to_world_attributes,
                "b v i j -> b (v h w) i j",
                h=image_h,
                w=image_w,
            ),
        )
        harmonics = rearrange(
            raw_sh,
            "b v h w (rgb d) -> b v h w rgb d",
            rgb=3,
            d=self.d_sh,
        )
        harmonics = harmonics * self.sh_mask
        harmonics_world = rotate_sh(
            harmonics,
            camera_to_world_attributes[:, :, None, None, None, :3, :3],
        )
        return Gaussians(
            means=rearrange(means, "b v h w c -> b (v h w) c"),
            scales=rearrange(scales, "b v h w c -> b (v h w) c"),
            rotations=rotations_world,
            harmonics=rearrange(
                harmonics_world,
                "b v h w rgb d -> b (v h w) rgb d",
            ),
            opacities=rearrange(opacities.float(), "b v h w d c -> b (v h w) d c"),
        )
