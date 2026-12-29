"""Read the fixed 140-scene preprocessed DL3DV benchmark and its camera bundles."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .preprocessing import prepare_image


@dataclass
class Views:
    rgb: torch.Tensor
    truth: torch.Tensor
    intrinsics: torch.Tensor
    w2c: torch.Tensor


def load_views(data_root: Path, sample: dict, resolution: int, device):
    root = data_root / sample["scene"].split("/")[0]
    frames = json.loads((root / "opencv_cameras.json").read_text())["frames"]
    if len(frames) != sample["num_frames"]:
        raise ValueError(f"Frame count differs from the manifest: {root}")

    def prepare(indices):
        rgb, truth, intr, extr = [], [], [], []
        for index in indices:
            f = frames[index]
            k = np.array(
                [[f["fx"], 0, f["cx"]], [0, f["fy"], f["cy"]], [0, 0, 1]], dtype=np.float32
            )
            with Image.open(root / f["file_path"]) as image:
                r, u, ki = prepare_image(image.convert("RGB"), k, resolution)
            rgb.append(r)
            truth.append(u)
            intr.append(ki)
            extr.append(f["w2c"])
        return Views(
            torch.stack(rgb).to(device),
            torch.from_numpy(np.stack(truth)).permute(0, 3, 1, 2).to(device).float() / 255,
            torch.from_numpy(np.stack(intr)).to(device).float()[None],
            torch.tensor(extr, device=device, dtype=torch.float32)[None],
        )

    return prepare(sample["source"]), prepare(sample["target"])
