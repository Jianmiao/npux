"""第二段是否为 c2 的「另一种顺序」：用多重集比对（不看顺序）。"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                  # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")

with safe_open(CKPT, framework="pt") as f:
    seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
    mod, inames = SC.build(f, seg, None, torch.float32)
mod.eval()
torch.manual_seed(0)
blob = compile_segment(mod, inames, [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)],
                       "float16")[0]
a = np.frombuffer(get_section(blob, ".data.ConstIO"), dtype="<f2")
w = mod.c2.weight.detach().numpy().astype(np.float16)
wv = w.transpose(0, 2, 3, 1).reshape(320, -1)
keys = [np.sort(r) for r in wv]
print("ConstIO 总长 %d 值；c2 首段 %d..%d" % (a.size, 2709472 // 2, (2709472 + 1843200) // 2))

P2 = 4552672 // 2
for idx in range(4):
    blk = a[P2 + idx * 2880: P2 + (idx + 1) * 2880]
    s = np.sort(blk)
    cand = [o for o in range(320) if np.array_equal(keys[o], s)]
    print("  第二段第 %d 块：多重集相同的通道 %s" % (idx, cand[:4]))
P1 = 2709472 // 2
for idx in range(2):
    blk = a[P1 + idx * 2880: P1 + (idx + 1) * 2880]
    s = np.sort(blk)
    cand = [o for o in range(320) if np.array_equal(keys[o], s)]
    print("  第一段第 %d 块：多重集相同的通道 %s" % (idx, cand[:4]))