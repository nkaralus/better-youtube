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

## Models (all x2, FP16 TensorRT, engine-only on RTX 5070)
| model | 540p->1080p | 720p->1440p | 1080p->4K | notes |
|---|---|---|---|---|
| `span` (Phips/2xHFA2kSPAN, CC BY 4.0) | 13.4 ms | 21.5 ms (47 FPS) | 53.2 ms (19 FPS) | best quality, 48 ch |
| `pulse` (Phips/PULSE, MIT) | - | 17.0 ms (59 FPS) | 37.3 ms (27 FPS) | 354k params |
| `pulse_fast` (Phips/PULSE, MIT) | - | 5.5 ms (182 FPS) | 13.5 ms (74 FPS) | 162k params, light clean-up only |

Build engines with `python scripts/setup_models.py --model pulse_fast --sizes 1280x720 1920x1080`, run with
`--backend ai --ai-model pulse_fast --ai-size 1280x720`. PULSE is a small clean-up upscaler, so expect less
restoration than SPAN; judge the picture yourself.

Frames go CUDA -> GL texture through CUDA-GL interop (no CPU readback). The HUD texture refreshes every 250 ms.
ONNX Runtime GPU is not used: its wheel needs CUDA 13 while torch here is cu128, so TensorRT is called directly.
