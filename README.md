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

## Models (x2, FP16 TensorRT, 1920x1080 -> 3840x2160, engine only, RTX 5070)
| model | ms | FPS | notes |
|---|---|---|---|
| `pulse_fast` (MIT) | 13.2 | 76 | light clean-up; the only 4K model that holds 60 FPS |
| `pulse` (MIT) | 30.4 | 33 | |
| `nomos_compact` (CC BY 4.0) | 50.6 | 20 | photo + JPEG-artifact trained, sharper |
| `nomos_span` (CC BY 4.0) | 54.2 | 18 | photo + JPEG-artifact trained, sharper |
| `span` (HFA2k, CC BY 4.0) | 49.5 | 20 | anime-tuned |
| RIFE v4.9 FP16, 1920x1088 | 14.8 | 68 | midpoint frame (checked: 36.3 dB vs 10.5 dB for a plain blend on a shifted test image) |

`--ai-model auto` (default) picks the heaviest model whose measured time fits `--target-fps`
(timings are recorded in `models/bench.json` by `scripts/setup_models.py`).
`--ai-size auto` keeps the native crop size (capped at 1920x1080; an exact 2:1 box filter for 4K browser frames).

## Controls
H/F1 HUD, U AI/shader, I RIFE doubling, C CAS, [ ] CAS strength, - = extra detail pass, T always-on-top,
F/F11/double-click fullscreen (current monitor), Esc leaves fullscreen (quits when windowed), Q quit, R re-crop.

## Limits to know
- Frame doubling needs a display faster than the capture rate. A 60 Hz display shows at most 60 FPS no matter what
  (with vsync each synthesized frame costs a vblank and capture drops to 30). Set 120/144 Hz in Windows display settings.
- Capturing a 4K fullscreen browser captures Chrome's own 2x enlargement of the 1080p stream, not the native video.
  Best input: a window whose video area is exactly 1920x1080 (`--crop L,T,R,B`), or fullscreen with the 2:1 box filter.
- Sharper models at 4K and RIFE together cost far more than a 16.6 ms frame (see the end-to-end numbers in the commit notes).
