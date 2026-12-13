"""Crop helpers. A crop is (left, top, right, bottom) in source pixels."""
from __future__ import annotations

import numpy as np

Crop = tuple[int, int, int, int]


def full(w: int, h: int) -> Crop:
    return (0, 0, w, h)


def fit_16_9(crop: Crop) -> Crop:
    """Largest centred 16:9 rectangle inside `crop`."""
    l, t, r, b = crop
    w, h = r - l, b - t
    if w * 9 > h * 16:  # too wide -> trim sides
        nw = h * 16 // 9
        l += (w - nw) // 2
        w = nw
    else:  # too tall -> trim bottom (keeps content under browser chrome)
        h = w * 9 // 16
    return (l, t, l + w, t + h)


def trim_uniform_bars(frame_bgra: np.ndarray, thresh: float = 4.0) -> Crop:
    """Remove flat-colour letterbox bars (e.g. black bars around a video)."""
    h, w = frame_bgra.shape[:2]
    small = frame_bgra[::4, ::4, :3].mean(axis=2)
    rows = np.flatnonzero(small.std(axis=1) > thresh)
    cols = np.flatnonzero(small.std(axis=0) > thresh)
    if rows.size < 8 or cols.size < 8:
        return full(w, h)
    return (int(cols[0]) * 4, int(rows[0]) * 4, min(w, (int(cols[-1]) + 1) * 4), min(h, (int(rows[-1]) + 1) * 4))


def parse_crop(spec: str) -> tuple[str, Crop | None]:
    """'none' | 'auto' | 'L,T,R,B' margins in px trimmed from each edge."""
    s = spec.strip().lower()
    if s in ("none", "auto"):
        return s, None
    parts = [int(p) for p in s.split(",")]
    if len(parts) != 4:
        raise ValueError("--crop expects none, auto, or four margins L,T,R,B")
    return "margins", (parts[0], parts[1], parts[2], parts[3])


def resolve_crop(mode: str, margins: Crop | None, frame_bgra: np.ndarray, chrome_top: int, force_16_9: bool) -> Crop:
    h, w = frame_bgra.shape[:2]
    if mode == "none":
        c = full(w, h)
    elif mode == "margins":
        l, t, r, b = margins
        c = (l, t, w - r, h - b)
    else:  # auto: skip browser chrome, trim bars
        c = (0, min(chrome_top, h // 2), w, h)
        sub = trim_uniform_bars(frame_bgra[c[1]:c[3], c[0]:c[2]])
        c = (c[0] + sub[0], c[1] + sub[1], c[0] + sub[2], c[1] + sub[3])
    if force_16_9:
        c = fit_16_9(c)
    l, t, r, b = c
    return (max(0, l), max(0, t), min(w, r), min(h, b))
