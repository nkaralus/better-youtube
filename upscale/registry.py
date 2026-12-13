"""Model registry: download / export / build engines, record measured speed, pick a model for a frame budget."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models" / "weights"
CACHE = ROOT / "models" / "trt_cache"
BENCH = ROOT / "models" / "bench.json"

HF = "https://huggingface.co"
SAFETENSORS = {   # key -> (url, file stem); exported to a fixed-shape FP16 ONNX
    "span": (f"{HF}/Phips/2xHFA2kSPAN/resolve/main/2xHFA2kSPAN.safetensors", "2xHFA2kSPAN"),               # CC BY 4.0, anime
    "nomos_span": (f"{HF}/Phips/2xNomosUni_span_multijpg/resolve/main/2xNomosUni_span_multijpg.safetensors", "2xNomosUni_span_multijpg"),  # CC BY 4.0, photo + JPEG artifacts
    "nomos_compact": (f"{HF}/Phips/2xNomosUni_compact_multijpg/resolve/main/2xNomosUni_compact_multijpg.safetensors", "2xNomosUni_compact_multijpg"),
}
ONNX_FILES = {    # MIT, ready-made FP16 ONNX with dynamic H/W
    "pulse": f"{HF}/Phips/PULSE/resolve/main/onnx/2x_pulse_fp16.onnx",
    "pulse_fast": f"{HF}/Phips/PULSE/resolve/main/onnx/2x_pulse_fast_fp16.onnx",
}
MODELS = ("pulse_fast", "pulse", "nomos_compact", "nomos_span", "span")   # light -> heavy (parameter count)
AUTO_RANK = ("pulse_fast", "pulse", "nomos_compact", "nomos_span")          # candidates for --ai-model auto (span is anime-tuned)


def engine_path(model: str, w: int, h: int) -> Path:
    return CACHE / f"{model}_{w}x{h}_fp16.engine"


def _download(url: str, dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dst)
    return dst


def ensure_onnx(model: str, w: int, h: int) -> Path:
    if model in ONNX_FILES:
        return _download(ONNX_FILES[model], WEIGHTS / f"{model}_2x_fp16.onnx")
    import torch
    from spandrel import ModelLoader

    url, stem = SAFETENSORS[model]
    st = _download(url, WEIGHTS / f"{stem}.safetensors")
    out = WEIGHTS / f"{model}_{w}x{h}_fp16.onnx"
    if not out.exists():
        net = ModelLoader().load_from_file(str(st)).model.eval().half().cuda()
        x = torch.rand(1, 3, h, w, device="cuda", dtype=torch.half)
        with torch.inference_mode():
            torch.onnx.export(net, x, str(out), input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
        print(f"exported {out.name}")
    return out


def _load_bench() -> dict:
    return json.loads(BENCH.read_text()) if BENCH.exists() else {}


def bench_ms(model: str, w: int, h: int) -> float | None:
    return _load_bench().get(model, {}).get(f"{w}x{h}")


def record_bench(model: str, w: int, h: int, ms: float) -> None:
    d = _load_bench()
    d.setdefault(model, {})[f"{w}x{h}"] = round(ms, 2)
    BENCH.write_text(json.dumps(d, indent=1))


def measure(model: str, w: int, h: int, n: int = 40) -> float:
    import torch
    from .trt_engine import TrtUpscaler

    up = TrtUpscaler(engine_path(model, w, h), (1, 3, h, w))
    x = torch.rand(1, 3, h, w, device="cuda", dtype=torch.half)
    for _ in range(10):
        up(x)
    t = time.perf_counter()
    for _ in range(n):
        up(x)
    ms = (time.perf_counter() - t) / n * 1000
    record_bench(model, w, h, ms)
    return ms


def ensure_engine(model: str, w: int, h: int) -> Path:
    from .trt_engine import build_engine

    ep = engine_path(model, w, h)
    if not ep.exists():
        onnx_path = ensure_onnx(model, w, h)
        CACHE.mkdir(parents=True, exist_ok=True)
        t = time.time()
        print(f"building FP16 TensorRT engine {model} {w}x{h} (one-off, ~1 min) ...")
        build_engine(onnx_path, ep, (1, 3, h, w))
        print(f"built in {time.time() - t:.0f}s")
    if bench_ms(model, w, h) is None:
        measure(model, w, h)
    return ep


def pick_auto(w: int, h: int, budget_ms: float) -> str:
    """Heaviest (sharpest) model whose measured engine time fits budget_ms; else the lightest."""
    for m in reversed(AUTO_RANK):
        ms = bench_ms(m, w, h)
        if ms is not None and ms <= budget_ms:
            return m
    return AUTO_RANK[0]
