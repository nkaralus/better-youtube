# better-youtube

Real-time, low-latency browser video upscaler for Windows 11, tuned for an NVIDIA RTX 5070 (12 GB).
It captures a chosen browser window (e.g. Chrome playing YouTube Live) and shows a super-resolved
picture in a borderless, resizable window.

## Status
Scaffold only (Step 1). Nothing is installed or runnable yet.

## Layout
- `capture/`  Windows Graphics Capture of the selected window, with crop / 16:9 auto-crop
- `upscale/`  AI backend (TensorRT / ONNX Runtime / PyTorch FP16) and the bicubic + CAS shader fallback
- `render/`   ModernGL / GLFW borderless window and HUD (resolution, FPS, frame time, VRAM)
- `models/`   ONNX weights and engine cache (git-ignored)
- `scripts/`  `setup_models.py` downloads / exports weights and builds the FP16 engine cache

## Planned usage
    run.bat
