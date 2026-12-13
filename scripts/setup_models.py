"""Download SPAN x2 weights, export ONNX, and warm the FP16 TensorRT engine cache.

    python scripts/setup_models.py [--sizes 1280x720 1920x1080] [--skip-engine]

Weights: Phips/2xHFA2kSPAN (CC BY 4.0), SPAN architecture, 2x. Engines are built per input size
(fixed shapes are faster) and cached in models/trt_cache/ so first run is the only slow one.
"""
from __future__ import annotations

import argparse
import os
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
WEIGHTS = ROOT / "models" / "weights"
CACHE = ROOT / "models" / "trt_cache"
URL = "https://huggingface.co/Phips/2xHFA2kSPAN/resolve/main/2xHFA2kSPAN.safetensors"
NAME = "2xHFA2kSPAN"


def download() -> Path:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    dst = WEIGHTS / f"{NAME}.safetensors"
    if not dst.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, dst)
    print(f"{dst.name}: {dst.stat().st_size / 1e6:.1f} MB sha256 {hashlib.sha256(dst.read_bytes()).hexdigest()[:16]}")
    return dst


def export_onnx(weights: Path, w: int, h: int) -> Path:
    import torch
    from spandrel import ModelLoader

    out = WEIGHTS / f"{NAME}_{w}x{h}_fp16.onnx"
    if out.exists():
        return out
    net = ModelLoader().load_from_file(str(weights)).model.eval().half().cuda()
    x = torch.rand(1, 3, h, w, device="cuda", dtype=torch.half)
    with torch.inference_mode():
        torch.onnx.export(net, x, str(out), input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
    print(f"exported {out.name}")
    return out


def engine_path(w: int, h: int) -> Path:
    return CACHE / f"{NAME}_{w}x{h}_fp16.engine"


def warm_engine(onnx_path: Path, w: int, h: int) -> None:
    import torch
    from upscale.trt_engine import TrtUpscaler, build_engine

    CACHE.mkdir(parents=True, exist_ok=True)
    ep = engine_path(w, h)
    if not ep.exists():
        t = time.time()
        print(f"building FP16 TensorRT engine for {w}x{h} (first run only) ...")
        build_engine(onnx_path, ep)
        print(f"engine built in {time.time() - t:.0f}s -> {ep.name}")
    up = TrtUpscaler(ep, (1, 3, h, w))
    x = torch.rand(1, 3, h, w, device="cuda", dtype=torch.half)
    for _ in range(10):
        up(x)
    t = time.perf_counter()
    for _ in range(50):
        up(x)
    ms = (time.perf_counter() - t) / 50 * 1000
    print(f"{w}x{h} -> {w*2}x{h*2}: {ms:.1f} ms/frame = {1000/ms:.0f} FPS (TensorRT FP16)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["1280x720"])
    ap.add_argument("--skip-engine", action="store_true")
    a = ap.parse_args()
    weights = download()
    for s in a.sizes:
        w, h = (int(v) for v in s.lower().split("x"))
        onnx_path = export_onnx(weights, w, h)
        if not a.skip_engine:
            warm_engine(onnx_path, w, h)


if __name__ == "__main__":
    sys.exit(main())
