# better-youtube

Real-time browser video upscaler for Windows 11, tuned for an RTX 5070 (12 GB). It captures a chosen
browser window (Windows Graphics Capture) and shows an upscaled picture in a borderless, resizable window.

## Quick start
    run.bat                       # window picker, bicubic + CAS shader path
    run.bat --window YouTube      # pick by title substring
    python scripts/setup_models.py --sizes 960x540 1280x720   # once: weights -> ONNX -> FP16 TensorRT engines
    run.bat --window YouTube --backend ai --ai-size 1280x720

Hotkeys: H/F1 HUD, U AI/shader, C CAS on/off, [ ] sharpness, T always-on-top, F fullscreen, R re-crop,
Q/Esc quit. Drag to move, drag the bottom-right corner (or scroll) to resize.

Crop: `--crop auto` (default; trims flat bars, then fits 16:9), `--chrome-top PX` to skip tabs/address bar,
`--crop none`, or `--crop L,T,R,B` margins. Easiest of all: use YouTube fullscreen so there is no browser chrome.

## Layout
- `capture/` WGC capture, window picker, crop helpers
- `render/` ModernGL + GLFW window, Catmull-Rom bicubic + CAS shaders, HUD
- `upscale/` SPAN x2 (Phips/2xHFA2kSPAN, CC BY 4.0) on native TensorRT 11 FP16
- `scripts/setup_models.py` download, export FP16 ONNX, build and benchmark engines
- `models/` weights and engines (git-ignored)

## Measured on RTX 5070 (SPAN x2, engine only)
| input -> output | TensorRT FP16 | PyTorch FP16 eager |
|---|---|---|
| 960x540 -> 1920x1080 | 13.4 ms (75 FPS) | n/a |
| 1280x720 -> 2560x1440 | 21.5 ms (47 FPS) | 45.5 ms |
| 1920x1080 -> 3840x2160 | 53.2 ms (19 FPS) | 99.2 ms |

So SPAN x2 reaches 60 FPS only from about 540p input. Higher targets need a lighter model (SPAN-F, compact).
Frames reach the GL window through a CPU readback (about 2 ms at 1080p); CUDA-GL interop is future work.
The ONNX Runtime GPU wheel needs CUDA 13 while torch here is cu128, hence the direct TensorRT API.
