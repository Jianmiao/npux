"""c2 区逐通道核对：自然序命中情况，判断是否通道顺序被打乱。"""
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
base = 2709472 // 2

hit = []
for o in range(320):
    blk = a[base + o * 2880: base + (o + 1) * 2880]
    hit.append(int((blk == wv[o]).sum()))
hit = np.array(hit)
print("每通道 2880 值中命中自然序的个数：min %d  max %d  mean %.1f"
      % (hit.min(), hit.max(), hit.mean()))
print("按 32 通道分组均值:", [int(hit[i:i + 32].mean()) for i in range(0, 320, 32)])
# 每通道最像哪个通道
best = []
for o in range(320):
    blk = a[base + o * 2880: base + (o + 1) * 2880]
    s = int((wv == blk).sum(1).max())
    best.append(s)
print("块与最像通道的匹配数: min %d max %d" % (min(best), max(best)))
print("前 10 块命中:", hit[:10].tolist())
print("第 160..169 块命中:", hit[160:170].tolist())