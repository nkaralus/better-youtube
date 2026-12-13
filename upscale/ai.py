"""AI backend: crop -> GPU resize to the engine's fixed size -> SPAN x2 (TensorRT FP16) -> BGRA uint8.

The engine has a fixed input size (built by scripts/setup_models.py). Any captured crop is resized on
the GPU to that size first, so --ai-size is a quality / speed dial independent of the window.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
NAME = "2xHFA2kSPAN"


def engine_file(w: int, h: int) -> Path:
    return ROOT / "models" / "trt_cache" / f"{NAME}_{w}x{h}_fp16.engine"


def available_sizes() -> list[tuple[int, int]]:
    out = []
    for p in (ROOT / "models" / "trt_cache").glob(f"{NAME}_*_fp16.engine"):
        w, h = p.stem.split("_")[1].split("x")
        out.append((int(w), int(h)))
    return sorted(out)


class AIUpscaler:
    scale = 2

    def __init__(self, size: tuple[int, int]):
        from .trt_engine import TrtUpscaler

        self.w, self.h = size
        ep = engine_file(*size)
        if not ep.exists():
            raise FileNotFoundError(f"{ep.name} missing - run: python scripts/setup_models.py --sizes {self.w}x{self.h}")
        self.trt = TrtUpscaler(ep, (1, 3, self.h, self.w))
        self._gpu_frame: torch.Tensor | None = None

    def stage(self, bgra: np.ndarray) -> None:
        """Copy the captured frame to the GPU. Call while the capture buffer is locked."""
        self._gpu_frame = torch.from_numpy(bgra).cuda()

    def run(self, crop: tuple[int, int, int, int]) -> np.ndarray:
        l, t, r, b = crop
        x = self._gpu_frame[t:b, l:r, :3]                  # HWC, BGR, uint8
        x = x.permute(2, 0, 1).flip(0).unsqueeze(0)       # 1 x RGB x H x W
        x = x.float().div_(255)
        if x.shape[-2:] != (self.h, self.w):
            x = F.interpolate(x, size=(self.h, self.w), mode="bilinear", antialias=True, align_corners=False)
        y = self.trt(x.half())                              # 1 x 3 x 2h x 2w, fp16, RGB
        y = y.clamp_(0, 1).mul(255).round_().to(torch.uint8)[0]   # 3 x 2h x 2w
        h2, w2 = y.shape[1:]
        out = torch.empty((h2, w2, 4), dtype=torch.uint8, device="cuda")
        out[..., 0] = y[2]; out[..., 1] = y[1]; out[..., 2] = y[0]; out[..., 3] = 255   # BGRA
        return out.cpu().numpy()
