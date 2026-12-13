"""better-youtube: capture a browser window and show it upscaled (and optionally frame-doubled) in a borderless window."""
from __future__ import annotations

import argparse
import ctypes
import time

from capture.capturer import WindowCapture
from capture.crop import parse_crop, resolve_crop
from capture.windows import list_windows, pick_window
from render.hud import vram_text
from render.renderer import Renderer
from render.window import OutputWindow


def base_size(cw: int, ch: int, spec: str) -> tuple[int, int]:
    """Inference input size. 'auto': native crop size, capped at 1920x1080 (integer ratios keep an exact box filter)."""
    if spec != "auto":
        w, h = (int(v) for v in spec.lower().split("x"))
        return w, h
    if abs(cw / ch - 16 / 9) < 0.02:
        return (1920, 1080) if cw >= 1920 else (cw // 16 * 16, cw // 16 * 9)
    s = min(1.0, 1920 / cw, 1080 / ch)
    return int(cw * s) // 8 * 8, int(ch * s) // 8 * 8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", help="list browser windows and exit")
    ap.add_argument("--window", help="capture the first window whose title contains this text")
    ap.add_argument("--all-windows", action="store_true", help="include non-browser windows in the picker")
    ap.add_argument("--crop", default="auto", help="none | auto | L,T,R,B margins in px (default auto)")
    ap.add_argument("--chrome-top", type=int, default=0, help="px of browser tabs/address bar to skip for --crop auto")
    ap.add_argument("--no-16x9", action="store_true", help="keep the cropped region's own aspect ratio")
    ap.add_argument("--scale", type=float, default=2.0, help="initial window size as a multiple of the cropped input")
    ap.add_argument("--topmost", action="store_true", help="start always-on-top (T toggles)")
    ap.add_argument("--no-hud", action="store_true", help="start with the HUD hidden (H / F1 toggles)")
    ap.add_argument("--no-vsync", action="store_true", help="disable vsync (frame doubling then needs a high-refresh display + vsync)")
    ap.add_argument("--sharpness", type=float, default=0.6, help="CAS strength 0..1")
    ap.add_argument("--detail", type=float, default=0.0, help="extra local-contrast pass 0..2")
    ap.add_argument("--backend", choices=("shader", "ai"), default="shader", help="shader = bicubic+CAS; ai = x2 on TensorRT")
    ap.add_argument("--ai-model", default="auto", help="auto | pulse_fast | pulse | nomos_compact | nomos_span | span")
    ap.add_argument("--ai-size", default="auto", help="auto (native crop, max 1920x1080) or WxH")
    ap.add_argument("--target-fps", type=float, default=60.0, help="frame budget used by --ai-model auto")
    ap.add_argument("--interp", action="store_true", help="start with RIFE frame doubling on (I toggles)")
    ap.add_argument("--no-sr-mid", action="store_true", help="scale RIFE midpoints with the shader instead of the AI model (cheaper)")
    ap.add_argument("--bench", type=float, default=0, help="run N seconds, print average FPS / ms, exit")
    args = ap.parse_args()

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    if args.list:
        for w in list_windows(not args.all_windows):
            print(w.label())
        return

    target = pick_window(args.window, not args.all_windows)
    print(f"Capturing: {target.label()}")
    mode, margins = parse_crop(args.crop)
    cap = WindowCapture(target.hwnd)
    cap.start()

    holder: dict = {}
    t0 = time.time()
    while "first" not in holder:
        cap.consume(-1, lambda b: holder.setdefault("first", b.copy()))
        if time.time() - t0 > 5 or cap.closed:
            cap.stop()
            raise SystemExit("No frames arrived from the target window (minimised or protected content?).")
        time.sleep(0.02)
    first = holder["first"]
    user_crop = resolve_crop(mode, margins, first, args.chrome_top, not args.no_16x9)
    cw, ch = user_crop[2] - user_crop[0], user_crop[3] - user_crop[1]
    base = base_size(cw, ch, args.ai_size)
    print(f"Input {first.shape[1]}x{first.shape[0]} -> crop {user_crop} ({cw}x{ch}) -> inference base {base[0]}x{base[1]}")

    win = OutputWindow((max(320, int(cw * args.scale)), max(180, int(ch * args.scale))), "better-youtube",
                       args.topmost, not args.no_vsync, cw / ch)
    win.show_hud = not args.no_hud
    r = Renderer(win.ctx)
    r.sharpness, r.detail = args.sharpness, args.detail
    r.crop = user_crop

    from upscale.pipeline import FramePipeline
    pipe = FramePipeline(base)
    pipe.sr_mid = not args.no_sr_mid
    backend = "shader"
    model_name = ""

    def set_backend(name: str) -> None:
        nonlocal backend, model_name
        if name == "ai":
            if pipe.ai is None:
                try:
                    from upscale import registry
                    from upscale.ai import AIUpscaler
                    model = args.ai_model
                    if model == "auto":
                        budget = 1000 / args.target_fps * 0.85 / (2 if (pipe.interp and pipe.sr_mid) else 1)
                        model = registry.pick_auto(*base, budget)
                    pipe.ai = AIUpscaler(base, model)
                    model_name = model
                except Exception as e:
                    print(f"AI backend unavailable: {e}")
                    return
            backend = "ai"
        else:
            backend = "shader"

    def set_interp(on: bool) -> None:
        if on and pipe.rife is None:
            try:
                from interpolate.rife import RifeInterpolator
                pipe.rife = RifeInterpolator(base)
            except Exception as e:
                print(f"RIFE unavailable: {e}")
                return
        pipe.interp = on

    if args.backend == "ai":
        set_backend("ai")
    if args.interp:
        set_interp(True)

    seq = -1
    cap_frames = out_frames = 0
    stat_t = time.perf_counter()
    cap_fps = out_fps = proc_ms = 0.0
    bench_start, bench_cap, bench_out, bench_ms, warmed = time.perf_counter(), 0, 0, 0.0, False
    try:
        while not win.should_close and not cap.closed:
            win.poll()
            for req in list(win.requests):
                win.requests.discard(req)
                if req == "cas":
                    r.cas_on = not r.cas_on
                elif req in ("sharp-", "sharp+"):
                    r.sharpness = min(1.0, max(0.0, r.sharpness + (0.1 if req == "sharp+" else -0.1)))
                elif req in ("detail-", "detail+"):
                    r.detail = min(2.0, max(0.0, r.detail + (0.1 if req == "detail+" else -0.1)))
                elif req == "backend":
                    set_backend("shader" if backend == "ai" else "ai")
                elif req == "interp":
                    set_interp(not pipe.interp)
                elif req == "recrop":
                    snap: dict = {}
                    cap.consume(-1, lambda b: snap.setdefault("f", b.copy()))
                    if "f" in snap:
                        user_crop = resolve_crop(mode, margins, snap["f"], args.chrome_top, not args.no_16x9)
                        win.set_aspect((user_crop[2] - user_crop[0]) / (user_crop[3] - user_crop[1]))

            t_a = time.perf_counter()
            gpu_path = backend == "ai" or pipe.interp
            if gpu_path:
                new_seq = cap.consume(seq, pipe.stage)
            else:
                new_seq = cap.consume(seq, r.upload_frame)
                r.crop = user_crop
            got_new = new_seq != seq
            seq = new_seq

            fb = win.fb_size
            if got_new and gpu_path:
                frames = pipe.run(user_crop)
                proc_ms = proc_ms * 0.9 + (time.perf_counter() - t_a) * 1000 * 0.1
                for i, f in enumerate(frames):
                    r.upload_gpu(f, i)
                    r.crop = (0, 0, f.shape[1], f.shape[0])
                    r.draw(fb, win.show_hud)
                    win.swap()
                    out_frames += 1
                cap_frames += 1
            else:
                if got_new:
                    cap_frames += 1
                    proc_ms = proc_ms * 0.9 + (time.perf_counter() - t_a) * 1000 * 0.1
                r.draw(fb, win.show_hud)
                win.swap()
                out_frames += 1 if got_new else 0
                if not got_new and args.no_vsync:
                    time.sleep(0.001)

            now = time.perf_counter()
            if now - stat_t >= 0.25:
                dt = now - stat_t
                cap_fps, out_fps = cap_frames / dt, out_frames / dt
                if args.bench and warmed:
                    bench_cap += cap_frames
                    bench_out += out_frames
                cap_frames = out_frames = 0
                stat_t = now
                c = user_crop
                label = (f"AI {model_name} {base[0]}x{base[1]}" if backend == "ai" else "bicubic")
                if pipe.interp:
                    label += " + RIFE"
                src = r.source_size or (0, 0)
                r.set_hud([
                    f"in  {c[2]-c[0]}x{c[3]-c[1]} -> base {base[0]}x{base[1]}",
                    f"out {src[0]}x{src[1]} -> win {fb[0]}x{fb[1]}  {label}",
                    f"Capture {cap_fps:5.1f} FPS   Output {out_fps:5.1f} FPS   ({win.refresh_hz} Hz display)",
                    f"{proc_ms:5.1f} ms/capture  [rife {pipe.ms['rife']:.1f}  sr {pipe.ms['sr']:.1f}  prep {pipe.ms['prep']:.1f}]",
                    f"CAS {r.sharpness:.1f}{'' if r.cas_on else ' (off)'}  detail {r.detail:.1f}   {vram_text()}",
                    "H hud  U ai  I interp  C cas  [ ] cas  - = detail  F full  Q quit",
                ])
                if args.bench:
                    if not warmed and now - bench_start >= 1.5:
                        warmed, bench_start, bench_ms = True, now, 0.0
                    elif warmed:
                        bench_ms += proc_ms
                        if now - bench_start >= args.bench:
                            el = now - bench_start
                            print(f"BENCH capture {bench_cap / el:.1f} FPS, output {bench_out / el:.1f} FPS, "
                                  f"{proc_ms:.1f} ms per captured frame [rife {pipe.ms['rife']:.1f} sr {pipe.ms['sr']:.1f} "
                                  f"prep {pipe.ms['prep']:.1f}] model={model_name or '-'} interp={pipe.interp} base={base[0]}x{base[1]}")
                            break
    finally:
        cap.stop()
        win.close()


if __name__ == "__main__":
    main()
