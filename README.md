# better-youtube

Real-time browser video upscaler for Windows 11, tuned for an RTX 5070 (12 GB). It captures a browser window
(Windows Graphics Capture), upscales it x2 on the GPU (TensorRT FP16) and shows it in a borderless, resizable window
with a locked 60 FPS present.

## Quick start (60 FPS)
    run.bat --window YouTube --backend ai          # picks the largest input size that holds 60 FPS, steps down if it slips
    run.bat --window YouTube                       # bicubic + CAS shader only (zero latency, no AI)
    run.bat --list                                 # show capturable browser windows

First AI run builds TensorRT engines for a few sizes (about a minute each, cached in `models/trt_cache/`).
Pre-build them: `python scripts/setup_models.py --model nomos_compact pulse_fast --sizes 1920x1080 1600x900 1280x720 1152x648 960x540 768x432`

Best input: fullscreen YouTube, or a window whose video area is exactly 1920x1080 (`--crop L,T,R,B` trims margins).
A 4K fullscreen browser is Chrome's own 2x enlargement of the video; it is reduced with an exact 2:1 box filter first.

## 60 FPS behaviour
- Inference runs on a worker thread; the window presents on vsync at the display rate and shows the newest finished
  frame. If inference runs late a frame repeats; output never drops to 30 FPS.
- `--ai-size auto` (default) picks the largest input size whose measured engine time + 4.5 ms overhead fits
  `--target-fps` (60 -> 16.2 ms). If the live frame time stays above 16.2 ms for about 45 frames it steps down one size
  (the HUD says so). `--no-adapt` disables that, `--ai-size WxH` forces a size.
- Models (`--ai-model`): `nomos_compact` (default, sharp, photo + JPEG-artifact trained), `nomos_span` (sharper, heavier),
  `pulse_fast` (light clean-up, holds 60 FPS at large sizes), `pulse`, `span` (anime-tuned).

## Measured on the RTX 5070 (x2 engine only, FP16)
| input | nomos_compact | nomos_span | pulse_fast |
|---|---|---|---|
| 1920x1080 -> 4K | 50.6 ms | 54.2 ms | 13.2 ms |
| 1280x720 -> 1440p | 14.8 ms | 22.0 ms | - |
| 1152x648 | 11.9 ms | 17.6 ms | - |
| 960x540 -> 1080p | 8.3 ms | 12.3 ms | - |

FP8 / INT8 (`scripts/quantize.py`, NVIDIA ModelOpt) were tried and do not change this: compact FP8 47.9 ms, compact INT8
34.7 ms (output check returned NaN), span INT8 66.6 ms (slower). No sharp model holds 60 FPS at 1080p -> 4K on this GPU.
In a live run with a busy GPU the loop costs 4-6 ms more than the engine, so expect about 540p -> 1080p for the
nomos models and larger inputs for `pulse_fast`.

## Hotkeys
| key | action |
|---|---|
| H / F1 | HUD (input/output size, capture and output FPS, ms per frame, VRAM) |
| U | AI <-> shader |
| C | CAS on/off |
| [ ] | CAS strength |
| - = | extra detail (local contrast) pass |
| F / F11 / double-click | borderless fullscreen on the current monitor |
| Esc | leave fullscreen (quits when windowed) |
| T | always on top |
| R | re-detect the crop |
| Q | quit |

Drag to move; drag the bottom-right corner or scroll to resize.

## Layout
`capture/` WGC capture, window picker, crop - `render/` ModernGL + GLFW, bicubic/CAS shaders, CUDA-GL interop, HUD -
`upscale/` TensorRT engines, model registry, size ladder, worker thread - `interpolate/` RIFE v4.9 (experimental,
`--interp`, off by default; it does not fit a 16.6 ms frame together with AI upscaling) - `scripts/` setup, quantize, tests.
ONNX Runtime GPU is not used (its wheel wants CUDA 13; torch here is cu128), TensorRT is called directly.

Weights: Phips PULSE (MIT), Phips Nomos-Uni / HFA2k SPAN (CC BY 4.0), RIFE49 ONNX from yuvraj108c/rife-onnx
(listed non-commercial).
