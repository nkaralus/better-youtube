"""Quantize an x2 model to FP8 / INT8 (NVIDIA ModelOpt PTQ) and build + benchmark a TensorRT engine.

    python scripts/quantize.py --model nomos_compact --mode fp8 --size 1920x1080 [--window YouTube]

Calibration uses real captured frames (--window) when given, otherwise synthetic textured frames.
The engine is saved as models/trt_cache/<model>_<mode>_<WxH>_fp16.engine and recorded in models/bench.json
under the key <model>_<mode>.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

from upscale import registry  # noqa: E402


def calibration_frames(w: int, h: int, window: str | None, n: int) -> np.ndarray:
    out = []
    if window:
        import torch
        from capture.capturer import WindowCapture
        from capture.windows import pick_window
        from upscale.ai import prepare

        cap = WindowCapture(pick_window(window, False).hwnd)
        cap.start()
        seq, t0 = -1, time.time()
        while len(out) < n and time.time() - t0 < 60:
            def grab(b):
                g = torch.from_numpy(b).cuda()
                out.append(prepare(g, (0, 0, b.shape[1], b.shape[0]), (w, h)).float().cpu().numpy())
            new = cap.consume(seq, grab)
            if new != seq:
                seq = new
                time.sleep(0.4)   # spread samples over time
            else:
                time.sleep(0.02)
        cap.stop()
    if not out:
        import cv2
        rng = np.random.default_rng(0)
        for _ in range(n):
            t = cv2.resize(rng.random((h // 8, w // 8, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            out.append(cv2.GaussianBlur(t, (0, 0), 1.0).transpose(2, 0, 1)[None])
    import cv2
    rng = np.random.default_rng(0)
    while len(out) < n:   # pad with synthetic frames when the page is static
        t = cv2.resize(rng.random((h // 8, w // 8, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        out.append(cv2.GaussianBlur(t, (0, 0), 1.0).transpose(2, 0, 1)[None])
    return np.concatenate(out, axis=0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="nomos_compact", choices=list(registry.SAFETENSORS))
    ap.add_argument("--mode", default="fp8", choices=("fp8", "int8"))
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--window", help="capture calibration frames from this window title")
    ap.add_argument("--samples", type=int, default=8)
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.lower().split("x"))

    import torch
    from spandrel import ModelLoader
    from modelopt.onnx.quantization import quantize
    from upscale.trt_engine import TrtUpscaler, build_engine

    key = f"{a.model}_{a.mode}"
    url, stem = registry.SAFETENSORS[a.model]
    st = registry._download(url, registry.WEIGHTS / f"{stem}.safetensors")
    fp32 = registry.WEIGHTS / f"{a.model}_dyn_fp32.onnx"
    if not fp32.exists():
        net = ModelLoader().load_from_file(str(st)).model.eval().float().cuda()
        with torch.inference_mode():
            torch.onnx.export(net, torch.rand(1, 3, h, w, device="cuda"), str(fp32), input_names=["input"],
                              output_names=["output"], opset_version=17, dynamo=False,
                              dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}})
        del net
    cw_, ch_ = 960, 544     # calibrate at reduced size: same statistics, far less memory
    calib = calibration_frames(cw_, ch_, a.window, a.samples)
    print(f"calibration {calib.shape}")
    qpath = registry.WEIGHTS / f"{key}_{w}x{h}.onnx"
    quantize(str(fp32), quantize_mode=a.mode, calibration_data={"input": calib}, calibration_eps=["cuda:0", "cpu"],
             output_path=str(qpath), high_precision_dtype="fp16", log_level="WARNING")
    ep = registry.engine_path(key, w, h)
    t = time.time()
    build_engine(qpath, ep, (1, 3, h, w))
    print(f"engine built in {time.time() - t:.0f}s")
    ms = registry.measure(key, w, h)
    print(f"{key} {w}x{h}: {ms:.1f} ms = {1000 / ms:.0f} FPS")

    # fidelity vs the FP16 engine on the same calibration frames
    fp16 = TrtUpscaler(registry.ensure_engine(a.model, w, h), (1, 3, h, w))
    q = TrtUpscaler(ep, (1, 3, h, w))
    x = torch.nn.functional.interpolate(torch.from_numpy(calib[:1]).cuda(), size=(h, w), mode="bilinear").half()
    ya, yb = fp16(x).float().clone(), q(x).float()
    mse = ((ya - yb) ** 2).mean().item()
    print(f"PSNR of {a.mode} vs FP16 output: {10 * np.log10(1 / max(mse, 1e-12)):.1f} dB")


if __name__ == "__main__":
    main()
