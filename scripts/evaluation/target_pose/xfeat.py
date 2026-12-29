from pathlib import Path
from typing import Any

import numpy as np
import torch


class XFeatMatcher:
    def __init__(self, weights: Path):
        from hifinvs_xfeat.xfeat import XFeat

        self.model = XFeat(weights=str(weights))
        self.top_k = 4096
        self.min_cossim = -1.0
        self.last_status = "ok"

    @staticmethod
    def _to_u8_hwc(x: torch.Tensor) -> np.ndarray:
        arr = (
            x.detach()
            .float()
            .nan_to_num(0.0, posinf=1.0, neginf=0.0)
            .clamp(0.0, 1.0)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        return (arr * 255.0).round().astype(np.uint8)

    @staticmethod
    def _empty_matches() -> tuple[np.ndarray, np.ndarray]:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty

    @staticmethod
    def _is_empty_xfeat_error(exc: Exception) -> bool:
        msg = str(exc)
        return "Expected reduction dim" in msg and "to have non-zero size" in msg

    @staticmethod
    def _normalize_matches(mk0: Any, mk1: Any) -> tuple[np.ndarray, np.ndarray]:
        if mk0 is None or mk1 is None:
            return XFeatMatcher._empty_matches()
        arr0 = np.asarray(mk0, dtype=np.float32)
        arr1 = np.asarray(mk1, dtype=np.float32)
        if arr0.size == 0 or arr1.size == 0:
            return XFeatMatcher._empty_matches()
        if arr0.ndim == 0 or arr1.ndim == 0:
            return XFeatMatcher._empty_matches()
        arr0 = arr0.reshape(-1, arr0.shape[-1])
        arr1 = arr1.reshape(-1, arr1.shape[-1])
        if arr0.shape[1] < 2 or arr1.shape[1] < 2:
            return XFeatMatcher._empty_matches()
        n = int(min(arr0.shape[0], arr1.shape[0]))
        if n <= 0:
            return XFeatMatcher._empty_matches()
        return arr0[:n, :2].astype(np.float32, copy=False), arr1[:n, :2].astype(
            np.float32, copy=False
        )

    def match(
        self, render_rgb: torch.Tensor, target_rgb: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        self.last_status = "ok"
        img0 = self._to_u8_hwc(render_rgb)
        img1 = self._to_u8_hwc(target_rgb)
        fn = getattr(self.model, "match_xfeat", None)
        if fn is None:
            raise RuntimeError("Installed XFeat does not expose match_xfeat(...).")
        try:
            out = fn(img0, img1, top_k=self.top_k, min_cossim=self.min_cossim)
        except IndexError as exc:
            if self._is_empty_xfeat_error(exc):
                self.last_status = "empty_features"
                return self._empty_matches()
            raise
        if isinstance(out, tuple) and len(out) >= 2:
            mk0, mk1 = out[0], out[1]
        elif isinstance(out, dict):
            mk0 = out.get("mkpts0", out.get("keypoints0", None))
            mk1 = out.get("mkpts1", out.get("keypoints1", None))
        else:
            raise RuntimeError(f"Unexpected XFeat match output type: {type(out)}")
        mk0_arr, mk1_arr = self._normalize_matches(mk0, mk1)
        if mk0_arr.shape[0] == 0:
            self.last_status = "empty_output"
        return mk0_arr, mk1_arr
