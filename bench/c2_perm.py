"""解出 c2 后半段的通道排列（以及段内是否自然序）。"""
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
half = 160 * 2880

perm, scores = [], []
for i in range(160):
    blk = a[base + half + i * 2880: base + half + (i + 1) * 2880]
    m = (wv == blk).sum(1)
    o = int(m.argmax())
    perm.append(o)
    scores.append(int(m[o]))
print("后半段 160 块的最佳匹配通道（前 24）:", perm[:24])
print("匹配分数: min %d max %d" % (min(scores), max(scores)))
print("覆盖的通道集合是否等于 160..319:", sorted(perm) == list(range(160, 320)))
if sorted(perm) != list(range(160, 320)):
    print("覆盖个数:", len(set(perm)), " 未覆盖:", sorted(set(range(160, 320)) - set(perm))[:10])
print("按块序前 12 个通道号差:", [perm[i + 1] - perm[i] for i in range(11)])