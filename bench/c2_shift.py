"""直接看 ConstIO 里 c2 区是否是「同一份数据平移复制」：对若干位移做整段相等比较。"""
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

LO, HI = 2709472 // 2, 6397792 // 2          # c2 区（值单位）
seg_arr = a[LO:HI]
print("c2 区长度 %d 值 (%d B)" % (seg_arr.size, seg_arr.size * 2))
for d in (460800, 462080, 921600, 924160, 1843200):
    if d >= seg_arr.size:
        continue
    x, y = seg_arr[:-d], seg_arr[d:]
    same = int((x == y).sum())
    print("  位移 %-8d 值：相同 %d / %d = %.2f%%" % (d, same, x.size, 100 * same / x.size))
# 与 c1 区比较形状
print("c1 区 =", 1843200 // 2, "值")