"""RIFE v4.9 frame interpolation (midpoint, t=0.5) on TensorRT FP16.

Weights: yuvraj108c/rife-onnx (rife49 ensemble ONNX; RIFE is MIT code, the converted file is listed non-commercial).
The ONNX is converted to FP16 and its float32 Casts patched, because TensorRT 11 only offers strongly-typed networks.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import tensorrt as trt
import torch
import torch.nn.functional as F

from upscale.registry import CACHE, WEIGHTS

URL = "https://huggingface.co/yuvraj108c/rife-onnx/resolve/main/rife49_ensemble_True_scale_1_sim.onnx"
_LOG = trt.Logger(trt.Logger.WARNING)


def padded(w: int, h: int) -> tuple[int, int]:
    return -(-w // 64) * 64, -(-h // 64) * 64


def _fp16_onnx() -> Path:
    out = WEIGHTS / "rife49_fp16.onnx"
    if out.exists():
        return out
    import onnx
    from onnxconverter_common import float16

    src = WEIGHTS / "rife49.onnx"
    if not src.exists():
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, src)
    m = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=False)
    for n in m.graph.node:
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == 1:
                    a.i = 10
    onnx.save(m, str(out))
    return out


def engine_file(w: int, h: int) -> Path:
    wp, hp = padded(w, h)
    return CACHE / f"rife49_{wp}x{hp}_fp16.engine"


def build(w: int, h: int) -> Path:
    wp, hp = padded(w, h)
    ep = engine_file(w, h)
    if ep.exists():
        return ep
    CACHE.mkdir(parents=True, exist_ok=True)
    b = trt.Builder(_LOG)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    p = trt.OnnxParser(net, _LOG)
    if not p.parse_from_file(str(_fp16_onnx())):
        raise RuntimeError("RIFE ONNX parse failed: " + "; ".join(str(p.get_error(i)) for i in range(p.num_errors)))
    cfg = b.create_builder_config()
    prof = b.create_optimization_profile()
    for i in range(net.num_inputs):
        t = net.get_input(i)
        shp = (1,) if t.name == "timestep" else (1, 3, hp, wp)
        prof.set_shape(t.name, shp, shp, shp)
    cfg.add_optimization_profile(prof)
    print(f"building RIFE engine {wp}x{hp} (one-off, ~1-2 min) ...")
    t0 = time.time()
    blob = b.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError("RIFE engine build failed")
    ep.write_bytes(bytes(blob))
    print(f"built in {time.time() - t0:.0f}s")
    return ep


class RifeInterpolator:
    def __init__(self, size: tuple[int, int]):
        self.w, self.h = size
        self.wp, self.hp = padded(*size)
        eng = trt.Runtime(_LOG).deserialize_cuda_engine(build(*size).read_bytes())
        self.ctx = eng.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.buf: dict[str, torch.Tensor] = {}
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.ctx.set_input_shape(n, (1,) if n == "timestep" else (1, 3, self.hp, self.wp))
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            dt = torch.half if eng.get_tensor_dtype(n) == trt.DataType.HALF else torch.float32
            self.buf[n] = torch.zeros(tuple(self.ctx.get_tensor_shape(n)), dtype=dt, device="cuda")
            self.ctx.set_tensor_address(n, self.buf[n].data_ptr())
        self.buf["timestep"].fill_(0.5)
        self.in0, self.in1 = self.buf["img0"], self.buf["img1"]
        self.out = self.buf["output"]

    def _load(self, dst: torch.Tensor, x: torch.Tensor) -> None:
        dst[:, :, : self.h, : self.w] = x
        if self.hp > self.h:
            dst[:, :, self.h:, : self.w] = x[:, :, -1:, :]
        if self.wp > self.w:
            dst[:, :, :, self.w:] = dst[:, :, :, self.w - 1: self.w]

    def __call__(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """x0, x1: 1x3xhxw fp16 RGB in [0,1] -> midpoint frame (a view of a reused buffer)."""
        with torch.cuda.stream(self.stream):
            self._load(self.in0, x0)
            self._load(self.in1, x1)
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.out[:, :, : self.h, : self.w]
