"""Per-captured-frame GPU pipeline: prepare -> (RIFE midpoint) -> (x2 upscale) -> BGRA frames to display."""
from __future__ import annotations

import time

import torch

from .ai import AIUpscaler, prepare, to_bgra


class FramePipeline:
    def __init__(self, base: tuple[int, int]):
        self.base = base
        self.ai: AIUpscaler | None = None
        self.rife = None
        self.interp = False
        self.sr_mid = True          # upscale the synthesized frame with the AI model too (else the shader scales it)
        self._gpu: torch.Tensor | None = None
        self._prev: torch.Tensor | None = None
        self.ms = {"prep": 0.0, "rife": 0.0, "sr": 0.0}

    def stage(self, bgra) -> None:
        """Copy the captured frame to the GPU (call while the capture buffer is locked)."""
        self._gpu = torch.from_numpy(bgra).cuda()

    def run(self, crop) -> list[torch.Tensor]:
        """Returns BGRA uint8 CUDA frames in display order: [midpoint?, current]."""
        t0 = time.perf_counter()
        x1 = prepare(self._gpu, crop, self.base)
        torch.cuda.current_stream().synchronize()
        t1 = time.perf_counter()
        frames: list[torch.Tensor] = []
        rife_ms = sr_ms = 0.0
        if self.interp and self.rife is not None and self._prev is not None:
            t = time.perf_counter()
            mid = self.rife(self._prev, x1)
            t2 = time.perf_counter()
            rife_ms = (t2 - t) * 1000
            frames.append(self.ai.upscale(mid, 0) if (self.ai and self.sr_mid) else to_bgra(mid, 0))
            sr_ms += (time.perf_counter() - t2) * 1000 if self.ai and self.sr_mid else 0.0
        t = time.perf_counter()
        frames.append(self.ai.upscale(x1, 1) if self.ai else to_bgra(x1, 1))
        torch.cuda.current_stream().synchronize()
        if self.ai:
            sr_ms += (time.perf_counter() - t) * 1000
        torch.cuda.current_stream().synchronize()
        self._prev = x1
        a = 0.9
        for k, v in (("prep", (t1 - t0) * 1000), ("rife", rife_ms), ("sr", sr_ms)):
            self.ms[k] = self.ms[k] * a + v * (1 - a)
        return frames
