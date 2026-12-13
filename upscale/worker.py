"""Inference worker thread: capture -> GPU pipeline -> latest-frame mailbox.

Presentation (vsync) runs on the main thread at the display rate and simply shows the newest finished frame,
so a late inference repeats one frame instead of missing the vblank and halving the output to 30 FPS.
"""
from __future__ import annotations

import threading
import time

import torch

from .pipeline import FramePipeline


class InferenceWorker(threading.Thread):
    def __init__(self, cap, pipe: FramePipeline, get_crop, on_slow=None, slow_ms: float = 16.2):
        super().__init__(daemon=True)
        self.cap, self.pipe, self.get_crop, self.on_slow, self.slow_ms = cap, pipe, get_crop, on_slow, slow_ms
        self._lock = threading.Lock()
        self._out: list[torch.Tensor] | None = None
        self._halt = threading.Event()
        self.frames = 0
        self.ms = 0.0            # EMA of total processing time per captured frame
        self._slow_run = 0

    def pop(self) -> list[torch.Tensor] | None:
        with self._lock:
            out, self._out = self._out, None
            return out

    def stop(self) -> None:
        self._halt.set()

    def run(self) -> None:
        stream = torch.cuda.Stream()
        seq = -1
        with torch.cuda.stream(stream):
            while not self._halt.is_set():
                t = time.perf_counter()
                new = self.cap.consume(seq, self.pipe.stage)
                if new == seq:
                    time.sleep(0.0005)
                    continue
                seq = new
                frames = [f.clone() for f in self.pipe.run(self.get_crop())]
                torch.cuda.current_stream().synchronize()
                with self._lock:
                    self._out = frames
                self.frames += 1
                dt = (time.perf_counter() - t) * 1000
                self.ms = dt if self.frames == 1 else self.ms * 0.9 + dt * 0.1
                # sustained overrun -> ask the owner to step the input size down
                self._slow_run = self._slow_run + 1 if self.ms > self.slow_ms else 0
                if self._slow_run >= 45 and self.on_slow:
                    self._slow_run = 0
                    self.on_slow()
