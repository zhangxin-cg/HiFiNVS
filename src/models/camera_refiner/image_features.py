from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .geometry import _autocast_context


class FrozenResNet18ImageFeatures(nn.Module):
    def __init__(self, ckpt_path: str) -> None:
        super().__init__()
        from torchvision.models import resnet18

        self.net = resnet18(weights=None)
        path = Path(str(ckpt_path))
        if not path.is_file():
            raise FileNotFoundError(
                f"ResNet18 image feature checkpoint not found: {path}. "
                "Download with `hifinvs-download-backbones --only resnet18 "
                "--root ./backbones` and pass "
                "`./backbones/resnet18/resnet18-f37072fd.pth`."
            )
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        self.net.requires_grad_(False)
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    def _features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = (x - self.mean.to(dtype=x.dtype)) / self.std.to(dtype=x.dtype)
        x0 = self.net.relu(self.net.bn1(self.net.conv1(x)))
        x1 = self.net.layer1(self.net.maxpool(x0))
        x2 = self.net.layer2(x1)
        return x0, x1, x2

    @torch.no_grad()
    def forward(
        self,
        rgb: torch.Tensor,
        *,
        output_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, v, c, h, w = rgb.shape
        x = rgb.reshape(b * v, c, h, w).float().clamp(0.0, 1.0)
        with _autocast_context(x.device, output_dtype):
            feats = self._features(x)
        return tuple(
            y.to(dtype=output_dtype).reshape(b, v, y.shape[1], y.shape[2], y.shape[3])
            for y in feats
        )
