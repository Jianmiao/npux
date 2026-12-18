import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from safetensors import safe_open

from npux.diffusion import seg_compile as SC
from bench.learn_seg import CKPT

ci = np.load(r"artifacts\layout\in4_c1b_ci0.npy")
reg = np.frombuffer(ci, "<f2").copy()
N = reg.size
with safe_open(CKPT, framework="pt") as f:
    seg = next(s for s in SC.scan(f) if s[0] == "in4_res")
    mod, _ = SC.build(f, seg, None, torch.float32)
w = mod.get_parameter("c1.weight").detach().numpy().astype(np.float16)

order = np.argsort(reg, kind="stable")
sr = reg[order]


def positions(v):
    lo = int(np.searchsorted(sr, v, "left"))
    hi = int(np.searchsorted(sr, v, "right"))
    return order[lo:hi]


base = 1396464
run = w[0, :, 0, 0]
got = reg[base:base + 320].astype(np.float32)
bad = np.flatnonzero(np.abs(got - run.astype(np.float32)) > 1e-3)
print("tap0 内不符个数 %d" % bad.size)
print("前 12 个不符下标：", bad[:12].tolist())
for i in bad[:6]:
    ps = positions(run[i])
    near = ps[(ps > base - 4096) & (ps < base + 8192)]
    print("  元素 %d 值 %.5f → 候选 %s （相对 base %s）"
          % (i, run[i], near[:4].tolist(), (near[:4] - base).tolist()))
# 前 320 里前段连续长度
first_bad = int(bad[0]) if bad.size else 320
print("tap0 连续前缀长度 %d" % first_bad)