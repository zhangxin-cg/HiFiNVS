"""HiFiNVS inference modules."""

from __future__ import annotations

import torch
import torch.nn as nn
from addict import Dict

from .backbones import build_depth_backbone
from .camera_refiner.refiner import SourceCameraUpdater
from .nvs.head import LocalAwareGaussian


class InferenceCore(nn.Module):
    """Only the backbone, trained NVS head and paired Camera Refiner."""

    def __init__(self, config: dict):
        super().__init__()
        self.depth_backbone = build_depth_backbone(config["depth_backbone"])
        self.depth_backbone.requires_grad_(False)
        self.model_config = config
        renderer = config["renderer"]
        self.render_sh_degree_cap = int(renderer["render_sh_degree_cap"])
        self.source_camera_updater_cfg: dict = {}
        self.source_camera_updater = None

        self.nvs_head = self._build_nvs_head()
        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1),
            persistent=False,
        )

    def _build_nvs_head(self):
        depth_head = self.depth_backbone.make_depth_head()
        native_dim = int(getattr(self.depth_backbone, "feat_dim", 1024))
        feature_dim = self.model_config["feature_dim"] or native_dim
        return LocalAwareGaussian(
            depth_refine_head=depth_head,
            native_feat_dim=native_dim,
            feat_dim=int(feature_dim),
            gsdpt_chunk_size=int(self.model_config["gsdpt_chunk_size"]),
        )

    def build_camera_refiner(self) -> SourceCameraUpdater:
        cfg = self.source_camera_updater_cfg
        return SourceCameraUpdater(
            image_feature_ckpt_path=str(cfg["image_feature_ckpt_path"]),
        )

    def forward_backbone(self, source_rgb: torch.Tensor):
        x = (source_rgb - self.img_mean) / self.img_std
        output = self.depth_backbone.forward_views(x)
        return output.x, output.as_prediction_dict(), output.feats

    def depth_context(self, features, d0: torch.Tensor, h: int, w: int) -> Dict:
        head = self.nvs_head
        outputs = head.depth_refine_pre(
            features,
            h,
            w,
            patch_start_idx=0,
            chunk_size=head.gsdpt_chunk_size,
            return_main_feature=True,
        )
        d1 = outputs[head.depth_key]
        if d1.ndim == 5 and d1.shape[2] == 1:
            d1 = d1[:, :, 0]
        d1 = (
            torch.nan_to_num(d1.float(), nan=1e-4, posinf=1e4, neginf=1e-4)
            .clamp(1e-4, 1e4)
            .to(d1.dtype)
        )
        depth_feature = outputs[f"{head.depth_key}_feature"].detach()
        return Dict(depth_stage1=d1, depth_feature=depth_feature)

    def build_gaussians(
        self,
        *,
        x_source: torch.Tensor,
        features,
        depth: torch.Tensor,
        depth_context: Dict,
        cameras: torch.Tensor,
        intrinsics: torch.Tensor,
        h: int,
        w: int,
    ):
        output = self.nvs_head(
            feats=features,
            images=x_source,
            depth=depth,
            extrinsics=cameras.float(),
            intrinsics=intrinsics.float(),
            h=h,
            w=w,
            depth_stage1=depth_context.depth_stage1,
            depth_feature=depth_context.depth_feature,
        )
        return Dict(output).gaussians
