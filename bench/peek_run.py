import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from safetensors import safe_open

from npux.diffusion import seg_compile as SC
from bench.learn_seg import CKPT

ci = np.load(r"artifacts\layout\in4_c1b_ci0.npy")
reg = np.frombuffer(ci, "<f2")
with safe_open(CKPT, framework="pt") as f:
    seg = next(s for s in SC.scan(f) if s[0] == "in4_res")
    mod, _ = SC.build(f, seg, None, torch.float32)
w = mod.get_parameter("c1.weight").detach().numpy()
w16 = w.astype(np.float16)
base = 1396464
print("原始 w[0,0:8,0,0]：", w[0, :8, 0, 0])
print("f16            ：", w16[0, :8, 0, 0])
print("落点 reg       ：", reg[base:base + 8])
print("相符元素数（前 64）：", int((reg[base:base + 64] == w16[0, :64, 0, 0]).sum()))
d = np.abs(reg[base:base + 320].astype(np.float32) - w16[0, :320, 0, 0].astype(np.float32))
print("前 320 个最大绝对差：", float(d.max()), "中位：", float(np.median(d)))
# 也看 tap1..tap8 的起点是否等于 tap0 + 328k
for t in range(9):
    p = base + 328 * t
    dd = np.abs(reg[p:p + 320].astype(np.float32) - w16[0, :320, t // 3, t % 3].astype(np.float32))
    print("  tap %d @ +%d：最大差 %.6f 中位 %.6f" % (t, p - base, dd.max(), np.median(dd)))