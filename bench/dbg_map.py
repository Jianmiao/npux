"""调试 automap 的索引与投票：先确认 c1 的元素在位模式索引里能被查到。"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                   # noqa: E402
from npux.diffusion.segments import compile_segment              # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")

with safe_open(CKPT, framework="pt") as f:
    seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
    mod, inames = SC.build(f, seg, None, torch.float32)
mod.eval()
torch.manual_seed(0)
blob = compile_segment(mod, inames, [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)],
                       "float16")[0]
arr = np.frombuffer(get_section(blob, ".data.ConstIO"), dtype="<f2")
bits = arr.view(np.uint16)
print("arr", arr.shape, arr.dtype, "bits", bits.dtype)

w = mod.c1.weight.detach().numpy().astype(np.float16)
fb = w.reshape(-1).view(np.uint16)
print("c1 前 4 值:", w.reshape(-1)[:4], "bits:", fb[:4])

v = int(fb[0])
pos = np.flatnonzero(bits == v)
print("值 %d 在 ConstIO 出现 %d 次，前 6 个位置: %s" % (v, pos.size, pos[:6]))
print("期望位置 884976 是否在其中:", 884976 in pos)
print("这些位置上真实的值:", arr[pos[:6]])

# 直接用 full-array 比较验证相位公式（不建索引）
per = 2880
o = np.arange(320)
j = o * per
g, jj = np.divmod(j, 460800)
b, pi = np.divmod(jj, 256)
r = (8 * (b % 32)) % 256
slot = g * 460800 + b * 256 + (pi + r) % 256 + 424176
print("c1 k0 预测位置:", slot[:4], " 实际锚点:", 1769952 // 2, 1775888 // 2, 1781312 // 2)