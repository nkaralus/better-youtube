"""CUDA <-> OpenGL interop: copy a CUDA uint8 HxWx4 tensor straight into a GL RGBA8 texture (no host round trip)."""
from __future__ import annotations

import torch
from cuda.bindings import runtime as cu

GL_TEXTURE_2D = 0x0DE1


def _check(res):
    err = res[0]
    if err != cu.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error {err}")
    return res[1:] if len(res) > 2 else (res[1] if len(res) == 2 else None)


class GLTextureWriter:
    def __init__(self, gl_texture_id: int, width: int, height: int):
        self.w, self.h = width, height
        flags = cu.cudaGraphicsRegisterFlags.cudaGraphicsRegisterFlagsWriteDiscard
        self.res = _check(cu.cudaGraphicsGLRegisterImage(gl_texture_id, GL_TEXTURE_2D, flags))

    def write(self, frame: torch.Tensor) -> None:
        """frame: CUDA uint8 contiguous (h, w, 4)."""
        assert frame.is_cuda and frame.dtype == torch.uint8 and frame.is_contiguous() and frame.shape == (self.h, self.w, 4)
        torch.cuda.current_stream().synchronize()  # frame is complete before CUDA-side copy on stream 0
        _check(cu.cudaGraphicsMapResources(1, self.res, 0))
        try:
            arr = _check(cu.cudaGraphicsSubResourceGetMappedArray(self.res, 0, 0))
            _check(cu.cudaMemcpy2DToArrayAsync(arr, 0, 0, frame.data_ptr(), self.w * 4, self.w * 4, self.h,
                                               cu.cudaMemcpyKind.cudaMemcpyDeviceToDevice, 0))
        finally:
            _check(cu.cudaGraphicsUnmapResources(1, self.res, 0))

    def close(self) -> None:
        if self.res is not None:
            cu.cudaGraphicsUnregisterResource(self.res)
            self.res = None
