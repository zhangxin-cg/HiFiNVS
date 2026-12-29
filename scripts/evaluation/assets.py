"""Reuse evaluation weights and cache official downloads on first use."""

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path

VGG_CHECKPOINT = "vgg16-397923af.pth"


def default_xfeat_path(backbones: Path) -> Path:
    existing = backbones / "xfeat" / "xfeat.pt"
    if existing.is_file():
        return existing.resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return (cache / "hifinvs" / "xfeat.pt").expanduser().resolve()


@contextmanager
def _download_lock(checkpoint: Path):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def prepare_xfeat(checkpoint: Path) -> None:
    if checkpoint.is_file():
        return
    import torch
    from hifinvs.weights.assets import MANIFEST

    with _download_lock(checkpoint):
        if checkpoint.is_file():
            return
        asset = json.loads(MANIFEST.read_text(encoding="utf-8"))["assets"]["xfeat"]
        print(f"[xfeat-download-start] {checkpoint}", flush=True)
        torch.hub.download_url_to_file(
            asset["url"], str(checkpoint), hash_prefix=asset["files"][0]["sha256"]
        )
        print(f"[xfeat-download-complete] {checkpoint}", flush=True)


def load_lpips(backbones: Path):
    import lpips
    import torch

    legacy_home = backbones / "torch-cache"
    if (legacy_home / "hub" / "checkpoints" / VGG_CHECKPOINT).is_file():
        os.environ.setdefault("TORCH_HOME", str(legacy_home))
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / VGG_CHECKPOINT
    if checkpoint.is_file():
        return lpips.LPIPS(net="vgg").eval()
    with _download_lock(checkpoint):
        return lpips.LPIPS(net="vgg").eval()
