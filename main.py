"""better-youtube: capture a browser window and show it upscaled in a borderless window."""
from __future__ import annotations

import argparse
import ctypes
import time

import glfw

from capture.capturer import WindowCapture
from capture.crop import parse_crop, resolve_crop
from capture.windows import list_windows, pick_window
from render.hud import vram_text
from render.renderer import Renderer
from render.window import OutputWindow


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
    ap.add_argument("--no-vsync", action="store_true", help="disable vsync (lower latency, may tear)")
    ap.add_argument("--backend", choices=("shader", "ai"), default="shader", help="shader = bicubic+CAS; ai = SPAN x2 on TensorRT")
    ap.add_argument("--ai-model", choices=("span", "pulse", "pulse_fast"), default="span", help="x2 model; pulse/pulse_fast are lighter")
    ap.add_argument("--ai-size", default="1280x720", help="engine input size WxH (see scripts/setup_models.py)")
    ap.add_argument("--bench", type=float, default=0, help="run N seconds, print average FPS / ms, exit")
    ap.add_argument("--sharpness", type=float, default=0.6, help="CAS strength 0..1")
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
    seq = cap.consume(-1, lambda b: holder.setdefault("first", b.copy()))
    t0 = time.time()
    while "first" not in holder:
        if time.time() - t0 > 5 or cap.closed:
            cap.stop()
            raise SystemExit("No frames arrived from the target window (is it minimised or protected content?).")
        time.sleep(0.02)
        seq = cap.consume(-1, lambda b: holder.setdefault("first", b.copy()))

    first = holder["first"]
    crop = resolve_crop(mode, margins, first, args.chrome_top, not args.no_16x9)
    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    print(f"Input {first.shape[1]}x{first.shape[0]} -> crop {crop} ({cw}x{ch})")

    wsize = (max(320, int(cw * args.scale)), max(180, int(ch * args.scale)))
    win = OutputWindow(wsize, "better-youtube", args.topmost, not args.no_vsync, cw / ch)
    win.show_hud = not args.no_hud
    r = Renderer(win.ctx)
    r.sharpness = args.sharpness
    r.crop = crop

    ai = None
    backend = "shader"

    def set_backend(name: str) -> None:
        nonlocal ai, backend
        if name == "ai":
            if ai is None:
                try:
                    from upscale.ai import AIUpscaler
                    w_, h_ = (int(v) for v in args.ai_size.lower().split("x"))
                    ai = AIUpscaler((w_, h_), args.ai_model)
                except Exception as e:  # missing engine etc. -> stay on the shader path
                    print(f"AI backend unavailable: {e}")
                    return
            backend = "ai"
        else:
            backend = "shader"
            r.crop = user_crop

    user_crop = crop
    if args.backend == "ai":
        set_backend("ai")

    seq = -1
    frames, stat_t, fps, proc_ms = 0, time.perf_counter(), 0.0, 0.0
    backend_name = "bicubic+CAS"
    bench_start, bench_frames, bench_ms = time.perf_counter(), 0, 0.0
    warmed = False
    try:
        while not win.should_close and not cap.closed:
            win.poll()
            for req in list(win.requests):
                win.requests.discard(req)
                if req == "cas":
                    r.cas_on = not r.cas_on
                elif req == "sharp-":
                    r.sharpness = max(0.0, r.sharpness - 0.1)
                elif req == "sharp+":
                    r.sharpness = min(1.0, r.sharpness + 0.1)
                elif req == "backend":
                    set_backend("shader" if backend == "ai" else "ai")
                elif req == "recrop":
                    snap: dict = {}
                    cap.consume(-1, lambda b: snap.setdefault("f", b.copy()))
                    if "f" in snap:
                        user_crop = resolve_crop(mode, margins, snap["f"], args.chrome_top, not args.no_16x9)
                        win.set_aspect((user_crop[2] - user_crop[0]) / (user_crop[3] - user_crop[1]))
                        if backend == "shader":
                            r.crop = user_crop

            t_a = time.perf_counter()

            if backend == "ai":
                new_seq = cap.consume(seq, ai.stage)
                got_new = new_seq != seq
                if got_new:
                    out = ai.run(user_crop)
                    r.upload_gpu(out)
                    r.crop = (0, 0, out.shape[1], out.shape[0])
            else:
                new_seq = cap.consume(seq, r.upload_frame)
                got_new = new_seq != seq
            seq = new_seq

            fb = win.fb_size
            r.draw(fb, win.show_hud)
            t_b = time.perf_counter()
            if got_new:
                bench_frames += 1
                bench_ms += (t_b - t_a) * 1000
                frames += 1
                proc_ms = proc_ms * 0.9 + (t_b - t_a) * 1000 * 0.1

            now = time.perf_counter()
            if now - stat_t >= 0.25:
                fps = frames / (now - stat_t)
                frames, stat_t = 0, now
                src = r.source_size or (0, 0)
                c = user_crop
                name = f"AI {args.ai_model} {args.ai_size} + CAS" if backend == "ai" else backend_name
                r.set_hud([
                    f"in  {c[2]-c[0]}x{c[3]-c[1]}  (window {src[0]}x{src[1]})",
                    f"out {fb[0]}x{fb[1]}   {name if r.cas_on else name.split(' +')[0]}  sharp {r.sharpness:.1f}",
                    f"{fps:5.1f} FPS   {proc_ms:.2f} ms/frame",
                    vram_text(),
                    "H hud  U ai/shader  C cas  [ ] sharp  T top  F full  R recrop  Q quit",
                ])
            win.swap()
            if args.bench and not warmed and now - bench_start >= 1.5:   # drop engine / cudnn warmup
                warmed, bench_start, bench_frames, bench_ms = True, now, 0, 0.0
            if args.bench and warmed and now - bench_start >= args.bench:
                el = now - bench_start
                print(f"BENCH {bench_frames / el:.1f} captured fps, {bench_ms / max(1, bench_frames):.2f} ms/frame (upload+draw), out {fb[0]}x{fb[1]}")
                break
            if not got_new and args.no_vsync:
                time.sleep(0.001)
    finally:
        cap.stop()
        win.close()


if __name__ == "__main__":
    main()
