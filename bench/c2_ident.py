"""认一认 c2 第二段（4,552,672 起）到底装的是哪个通道、什么顺序。"""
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
wv = w.transpose(0, 2, 3, 1).reshape(320, -1)          # [o][p*320+k]

# 第二段起点：c1 区末尾之后
P2 = 4552672 // 2
print("第二段起点 %d（值）" % P2)
for idx in range(3):
    blk = a[P2 + idx * 2880: P2 + (idx + 1) * 2880]
    best = max(range(320), key=lambda o: int((wv[o] == blk).sum()))
    n = int((wv[best] == blk).sum())
    print("  第 %d 块：最像通道 %d（匹配 %d/2880）" % (idx, best, n))
    # 也试平面重排：按 k 主序
    blk2 = blk.reshape(9, 320)
    for o in (best,):
        nat = (wv[o].reshape(9, 320) == blk2).sum()
        print("     以 [9,320] 形状比对通道 %d：%d/2880" % (o, nat))

# 第一段起点做同样的认领，确认对照
P1 = 2709472 // 2
for idx in range(2):
    blk = a[P1 + idx * 2880: P1 + (idx + 1) * 2880]
    best = max(range(320), key=lambda o: int((wv[o] == blk).sum()))
    print("  第一段第 %d 块：最像通道 %d（%d/2880）"
          % (idx, best, int((wv[best] == blk).sum())))