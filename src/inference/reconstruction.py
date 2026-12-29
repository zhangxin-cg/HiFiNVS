"""Source-view reconstruction and render-aware camera refinement."""

from __future__ import annotations

from typing import Any

import torch
from addict import Dict
from depth_anything_3.utils.geometry import as_homogeneous

from ..rendering.renderer import render_feedback, render_views
from ..types import Reconstruction, SourceEncoding
from ..weights.registry import ModelSpec, get_model_spec
from .encoding import _autocast, encode_sources


def _source_means(gaussians: Any, views: int, h: int, w: int) -> torch.Tensor:
    means = gaussians.means
    if means.ndim == 5 and tuple(means.shape[:2]) == (1, views):
        return means.detach()
    if int(means.numel() // 3) != views * h * w:
        raise RuntimeError(
            f"Cannot reshape Gaussian means {tuple(means.shape)} to source image grid"
        )
    return means.detach().reshape(1, views, h, w, 3)


class Reconstructor:
    """Reconstruct Gaussians and refine the source cameras."""

    def __init__(self, core: torch.nn.Module, model_id: str, device: torch.device | str):
        self.core = core.eval().requires_grad_(False)
        self.spec: ModelSpec = get_model_spec(model_id)
        self.device = torch.device(device)
        if str(core.depth_backbone.name).lower() != self.spec.backbone:
            raise ValueError(
                f"{model_id} requires {self.spec.backbone}, loaded {core.depth_backbone.name}"
            )
        if core.source_camera_updater is None:
            raise ValueError(
                "The paired Camera Refiner must be loaded before pipeline construction"
            )

    def encode(self, source_rgb: torch.Tensor) -> SourceEncoding:
        return encode_sources(self.core, self.device, source_rgb)

    def _build_gaussians(
        self,
        x_source: torch.Tensor,
        features: list[Any],
        depth: torch.Tensor,
        depth_context: Dict,
        cameras: torch.Tensor,
        intrinsics: torch.Tensor,
        h: int,
        w: int,
    ):
        return self.core.build_gaussians(
            x_source=x_source,
            features=features,
            depth=depth,
            depth_context=depth_context,
            cameras=cameras,
            intrinsics=intrinsics,
            h=h,
            w=w,
        )

    @torch.inference_mode()
    def reconstruct_posed(
        self,
        encoding: SourceEncoding,
        source_w2c: torch.Tensor,
        source_intrinsics: torch.Tensor,
    ) -> Reconstruction:
        """Build one scene with caller-supplied source cameras and no refiner."""
        source_w2c = as_homogeneous(source_w2c).to(self.device, torch.float32)
        source_intrinsics = source_intrinsics.to(self.device, torch.float32)
        expected_views = int(encoding.source_rgb.shape[0])
        if tuple(source_w2c.shape[:2]) != (1, expected_views):
            raise ValueError(
                f"Expected source W2C [1,{expected_views},4,4], got {tuple(source_w2c.shape)}"
            )
        if tuple(source_intrinsics.shape) != (1, expected_views, 3, 3):
            raise ValueError(
                f"Expected source intrinsics [1,{expected_views},3,3], got {tuple(source_intrinsics.shape)}"
            )
        w, h = encoding.image_size
        with _autocast(self.device):
            gaussians = self._build_gaussians(
                encoding.x_source,
                encoding.features,
                encoding.depth,
                encoding.depth_context,
                source_w2c,
                source_intrinsics,
                h,
                w,
            )
        return Reconstruction(gaussians, source_w2c, source_intrinsics, (w, h))

    @torch.inference_mode()
    def reconstruct_unposed(self, encoding: SourceEncoding) -> Reconstruction:
        """Rebuild the scene after one camera update."""
        source_rgb = encoding.source_rgb
        source_w2c = encoding.predicted_w2c
        source_k = encoding.predicted_intrinsics
        views = int(source_rgb.shape[0])
        w, h = encoding.image_size
        with _autocast(self.device):
            g0 = self._build_gaussians(
                encoding.x_source,
                encoding.features,
                encoding.depth,
                encoding.depth_context,
                source_w2c,
                source_k,
                h,
                w,
            )

        with torch.autocast(device_type=self.device.type, enabled=False):
            feedback_rgb, feedback_depth = render_feedback(g0, source_w2c, source_k, h, w)
            update = self.core.source_camera_updater(
                source_rgb=source_rgb.unsqueeze(0).float(),
                target_rgb=source_rgb.unsqueeze(0).float(),
                render_rgb0=feedback_rgb.float(),
                source_means_world=_source_means(g0, views, h, w).float(),
                target_depth=feedback_depth.float(),
                cam0_w2c=source_w2c,
                source_intrinsics=source_k,
                target_w2c=source_w2c,
                target_intrinsics=source_k,
                residual_scale_target_w2c=source_w2c,
            )
            refined_w2c = update.cam1_w2c.detach().float()
            refined_k = update.get("source_intrinsics1", source_k).detach().float()
        del update, feedback_rgb, feedback_depth, g0

        with _autocast(self.device):
            g1 = self._build_gaussians(
                encoding.x_source,
                encoding.features,
                encoding.depth,
                encoding.depth_context,
                refined_w2c,
                refined_k,
                h,
                w,
            )
        return Reconstruction(g1, refined_w2c, refined_k, (w, h))

    @torch.inference_mode()
    def reconstruct(self, source_rgb: torch.Tensor) -> Reconstruction:
        """Convenience entrypoint for the public unposed inference path."""
        return self.reconstruct_unposed(self.encode(source_rgb))

    @torch.inference_mode()
    def render(
        self,
        reconstruction: Reconstruction,
        target_w2c: torch.Tensor,
        target_intrinsics: torch.Tensor,
        output_size: tuple[int, int] | None = None,
        *,
        mode: str = "RGB+ED",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        intrinsics_width, intrinsics_height = reconstruction.image_size
        width, height = output_size or reconstruction.image_size
        return render_views(
            reconstruction.gaussians,
            target_w2c.to(self.device),
            target_intrinsics.to(self.device),
            height,
            width,
            intrinsics_height,
            intrinsics_width,
            mode=mode,
        )
