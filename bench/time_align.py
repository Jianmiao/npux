"""给对齐各步计时，找出慢在哪。"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
import bench.memguard  # noqa: F401
import numpy as np
import torch
from safetensors import safe_open

from npux.diffusion import align as AL
from npux.diffusion import seg_compile as SC
from npux.diffusion.constio import get_section, scan_tables
from bench.learn_seg import CKPT, compile_tpl, inputs_for, build_index

SEG = sys.argv[1] if len(sys.argv) > 1 else "in4_res"

with safe_open(CKPT, framework="pt") as f:
    seg = next(s for s in SC.scan(f) if s[0] == SEG)
    mod, inames = SC.build(f, seg, None, torch.float32)
mod.eval()
xs = inputs_for(mod, inames, 135, 240)
t = time.time(); blob = compile_tpl(mod, inames, xs); print("compile %.1fs" % (time.time() - t), flush=True)
ci = get_section(blob, ".data.ConstIO")
arr = np.frombuffer(ci, "<f2"); areg = arr.copy()
print("ConstIO %.1f MB" % (len(ci) / 2 ** 20), flush=True)

t = time.time(); pos, cnt = AL._positions_fn(areg); print("positions_fn %.1fs" % (time.time() - t), flush=True)
t = time.time(); idx = AL.build_window_index(areg); print("window_index %.1fs" % (time.time() - t), flush=True)
t = time.time(); tables = [x for x in scan_tables(ci, 8) if x.start + len(x) * 16 <= len(ci)]
print("scan_tables %.1fs (%d 张)" % (time.time() - t, len(tables)), flush=True)

for name, p in mod.named_parameters():
    a = p.detach().numpy()
    if a.ndim < 2:
        print("  %-28s %s  跳过(1D)" % (name, tuple(a.shape)), flush=True)
        continue
    t = time.time()
    best = AL.best_order(areg, a, idx, pos, cnt)
    dt = time.time() - t
    tag, segs, cov, size = best
    print("  %-28s %-10s %5.1fs 段数 %6d 覆盖 %d/%d"
          % (name, tuple(a.shape), dt, len(segs), cov, size), flush=True)