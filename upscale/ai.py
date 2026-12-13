"""Frame prep (crop, exact box downscale) and the x2 TensorRT upscaler. Everything stays on the GPU."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import registry
from .trt_engine import TrtUpscaler

Crop = tuple[int, int, int, int]


def prepare(gpu_bgra: torch.Tensor, crop: Crop, size: tuple[int, int]) -> torch.Tensor:
    """HxWx4 uint8 BGRA (CUDA) -> 1x3xhxw fp16 RGB in [0,1] at `size` (w, h).
    Integer ratios use an exact box filter (e.g. a 4K browser frame holding a 1080p video returns to ~native)."""
    l, t, r, b = crop
    x = gpu_bgra[t:b, l:r, :3].permute(2, 0, 1).flip(0).unsqueeze(0).float().div_(255)
    ch, cw = b - t, r - l
    w, h = size
    if (cw, ch) != (w, h):
        if cw % w == 0 and ch % h == 0 and cw // w == ch // h:
            x = F.avg_pool2d(x, cw // w)
        else:
            x = F.interpolate(x, size=(h, w), mode="bilinear", antialias=True, align_corners=False)
    return x.half()


_BUFS: dict = {}


def to_bgra(x: torch.Tensor, slot: int = 0) -> torch.Tensor:
    """1x3xHxW RGB in [0,1] -> HxWx4 uint8 BGRA (CUDA). The buffer is reused per (size, slot): consume it before the next call."""
    h, w = x.shape[-2:]
    buf = _BUFS.get((h, w, slot))
    if buf is None:
        buf = _BUFS[(h, w, slot)] = torch.full((h, w, 4), 255, dtype=torch.uint8, device=x.device)
    y = x[0].to(torch.half).mul(255).add_(0.5).clamp_(0, 255)
    buf[..., :3] = y.flip(0).permute(1, 2, 0)
    return buf


class AIUpscaler:
    scale = 2

    def __init__(self, size: tuple[int, int], model: str):
        self.w, self.h, self.model = size[0], size[1], model
        self.trt = TrtUpscaler(registry.ensure_engine(model, self.w, self.h), (1, 3, self.h, self.w))

    def upscale(self, x: torch.Tensor, slot: int = 0) -> torch.Tensor:
        """x: 1x3xhxw fp16 -> HxWx4 uint8 BGRA at 2x."""
        return to_bgra(self.trt(x), slot)
