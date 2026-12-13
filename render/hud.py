"""HUD text is drawn with OpenCV into an RGBA image, uploaded as a small texture."""
from __future__ import annotations

import cv2
import numpy as np

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # no NVML -> HUD shows n/a
    pynvml = None
    _NVML = None


def vram_text() -> str:
    if _NVML is None:
        return "VRAM n/a"
    m = pynvml.nvmlDeviceGetMemoryInfo(_NVML)
    return f"VRAM {m.used / 2**30:.1f} / {m.total / 2**30:.1f} GB"


def render_hud(lines: list[str], width: int = 430, line_h: int = 26) -> np.ndarray:
    h = line_h * len(lines) + 14
    img = np.zeros((h, width, 4), np.uint8)
    img[:] = (0, 0, 0, 150)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, 12 + line_h * (i + 1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255, 255), 1, cv2.LINE_AA)
    return img
