"""Native TensorRT (FP16, strongly typed) engine build + zero-copy execution on torch CUDA tensors."""
from __future__ import annotations

from pathlib import Path

import tensorrt as trt
import torch

_LOG = trt.Logger(trt.Logger.WARNING)
_TORCH_DTYPE = {trt.DataType.HALF: torch.half, trt.DataType.FLOAT: torch.float32}


def build_engine(onnx_path: Path, engine_path: Path, in_shape: tuple[int, int, int, int], opt_level: int = 3) -> None:
    """Build a fixed-shape engine. Models with dynamic H/W get a single-shape optimisation profile."""
    builder = trt.Builder(_LOG)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, _LOG)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.builder_optimization_level = opt_level
    inp = net.get_input(0)
    if -1 in tuple(inp.shape):
        prof = builder.create_optimization_profile()
        prof.set_shape(inp.name, in_shape, in_shape, in_shape)
        cfg.add_optimization_profile(prof)
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    engine_path.write_bytes(bytes(blob))


class TrtUpscaler:
    """Runs a fixed-shape engine. Input/output are CUDA NCHW tensors in [0, 1]; dtype follows the engine."""

    def __init__(self, engine_path: Path, in_shape: tuple[int, int, int, int]):
        rt = trt.Runtime(_LOG)
        self.engine = rt.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.in_name, self.out_name = self.engine.get_tensor_name(0), self.engine.get_tensor_name(1)
        self.in_shape = in_shape
        self.ctx.set_input_shape(self.in_name, in_shape)
        self.out_shape = tuple(self.ctx.get_tensor_shape(self.out_name))
        self.stream = torch.cuda.Stream()
        self.inp = torch.empty(in_shape, dtype=_TORCH_DTYPE[self.engine.get_tensor_dtype(self.in_name)], device="cuda")
        self.out = torch.empty(self.out_shape, dtype=_TORCH_DTYPE[self.engine.get_tensor_dtype(self.out_name)], device="cuda")
        self.ctx.set_tensor_address(self.in_name, self.inp.data_ptr())
        self.ctx.set_tensor_address(self.out_name, self.out.data_ptr())

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the (reused) output buffer."""
        with torch.cuda.stream(self.stream):
            self.inp.copy_(x, non_blocking=True)
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.out
