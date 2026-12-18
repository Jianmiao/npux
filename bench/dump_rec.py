"""直接 dump 几条 16 B 记录的十六进制，判断字段语义。"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                     # noqa: E402
from npux.diffusion.constio import get_section                    # noqa: E402
from npux.diffusion.segments import compile_segment               # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")

with safe_open(CKPT, framework="pt") as f:
    seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
    mod, inames = SC.build(f, seg, None, torch.float32)
mod.eval()
torch.manual_seed(0)
blob = compile_segment(mod, inames, [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)],
                       "float16")[0]
ci = get_section(blob, ".data.ConstIO")
params = dict(mod.named_parameters())

for start, n, note in ((2528, 320, "c1?"), (2706912, 160, "c2 g0"), (5479392, 160, "c2 g1")):
    print("== 表 @%d（%s，n=%d）" % (start, note, n))
    for i in (0, 1, 2):
        rec = ci[start + i * 16: start + i * 16 + 16]
        u = struct.unpack("<IIII", rec)
        f = struct.unpack("<ffff", rec)
        print("   [%d] hex %s" % (i, rec.hex(" ")))
        print("       u32 %s" % (u,))
        print("       f32 %s" % (["%.6g" % x for x in f],))

print("\nc1.bias[:4]:", params["c1.bias"].detach().numpy().reshape(-1)[:4])
print("c2.bias[:4]:", params["c2.bias"].detach().numpy().reshape(-1)[:4])
print("n1.weight[:4]:", params["n1.weight"].detach().numpy().reshape(-1)[:4])
print("n1.bias[:4]:", params["n1.bias"].detach().numpy().reshape(-1)[:4])