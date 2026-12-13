"""Download weights, export FP16 ONNX, build TensorRT engines and record their speed (models/bench.json).

    python scripts/setup_models.py --model nomos_span pulse_fast --sizes 1920x1080
    python scripts/setup_models.py --model all --sizes 1920x1080 --rife

Models: pulse_fast, pulse (MIT), nomos_compact, nomos_span, span (CC BY 4.0). --rife also builds RIFE v4.9.
Engines are fixed-shape and cached in models/trt_cache/, so this is slow only once.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from upscale import registry  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", default=["pulse_fast"], help="model keys or 'all'")
    ap.add_argument("--sizes", nargs="+", default=["1920x1080"], help="engine input sizes WxH")
    ap.add_argument("--rife", action="store_true", help="also build the RIFE frame-interpolation engine")
    a = ap.parse_args()
    models = list(registry.MODELS) if "all" in a.model else a.model
    for s in a.sizes:
        w, h = (int(v) for v in s.lower().split("x"))
        for m in models:
            registry.ensure_engine(m, w, h)
            ms = registry.bench_ms(m, w, h)
            print(f"{m:14s} {w}x{h} -> {w*2}x{h*2}: {ms:.1f} ms = {1000/ms:.0f} FPS (engine only)")
        if a.rife:
            from interpolate.rife import RifeInterpolator
            RifeInterpolator((w, h))
            print(f"RIFE49 engine ready for {w}x{h}")


if __name__ == "__main__":
    main()
