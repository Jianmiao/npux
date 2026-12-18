"""在整个 ConstIO 里按「16 值指纹」搜 c2 的通道 160/200/319 在哪。"""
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
wv = mod.c2.weight.detach().numpy().astype(np.float16).transpose(0, 2, 3, 1).reshape(320, -1)


def find(needle, arr, limit=8):
    n = needle.size
    # 用第一值做粗筛
    idx = np.flatnonzero(arr == needle[0])
    idx = idx[idx + n <= arr.size]
    out = []
    for i in idx:
        if np.array_equal(arr[i:i + n], needle):
            out.append(int(i))
            if len(out) >= limit:
                break
    return out


for o in (160, 161, 200, 319):
    hits = find(wv[o][:24], a)
    print("c2 通道 %-3d 前 24 值指纹命中位置: %s" % (o, hits[:6]))
    for h in hits[:2]:
        # 该位置起 2880 是否整块相等
        full = int((a[h:h + 2880] == wv[o]).sum())
        print("    @%d（%d B）整块匹配 %d/2880" % (h, h * 2, full))