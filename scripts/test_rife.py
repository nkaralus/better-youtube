"""Sanity check: RIFE midpoint of a shifted textured image vs ground truth and vs a plain 50/50 blend."""
import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2, numpy as np, torch
from interpolate.rife import RifeInterpolator

W, H, S = 1920, 1080, 24
rng = np.random.default_rng(1)
tex = cv2.resize(rng.random((135, 240, 3)).astype(np.float32), (W + 64, H), interpolation=cv2.INTER_CUBIC)
tex = cv2.GaussianBlur(tex, (0, 0), 1.2)
def crop(dx): return tex[:, 32 + dx: 32 + dx + W]
f0, f1, gt = crop(-S // 2), crop(S // 2), crop(0)
t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None].half().cuda()
r = RifeInterpolator((W, H))
mid = r(t(f0), t(f1)).float().cpu()[0].numpy().transpose(1, 2, 0)
psnr = lambda a, b: 10 * np.log10(1 / np.mean((a[:, 64:-64] - b[:, 64:-64]) ** 2))
print(f"PSNR vs truth: RIFE {psnr(mid, gt):.1f} dB | 50/50 blend {psnr((f0 + f1) / 2, gt):.1f} dB")
x0, x1 = t(f0), t(f1)
for _ in range(5): r(x0, x1)
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(40): r(x0, x1)
print(f"RIFE49 {W}x{H}: {(time.perf_counter() - t0) / 40 * 1000:.1f} ms")
