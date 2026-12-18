"""扫 in1_res 的 ConstIO 里所有 16 B 记录表，看它们对应哪个张量。"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section, scan_tables      # noqa: E402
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
ci = get_section(blob, ".data.ConstIO")
tabs = scan_tables(ci, min_entries=4)
print("表数量 %d" % len(tabs))
params = dict(mod.named_parameters())

for t in tabs:
    offs = t.offsets()
    biases = np.array(t.biases(), np.float32)
    print("表 @%-8d n=%-4d off %d..%d step %s" %
          (t.start, len(t), offs[0], offs[-1],
           sorted({offs[i+1]-offs[i] for i in range(len(offs)-1)})[:5]))
    # 和哪个参数对得上
    for name, p in params.items():
        v = p.detach().numpy().astype(np.float32).reshape(-1)
        if v.size == len(biases):
            d = np.abs(np.float16(v).astype(np.float32) - np.float16(biases).astype(np.float32))
            if d.max() < 1e-6:
                print("     ← 与 %s 完全一致" % name)
        elif v.size >= len(biases) and len(biases) in (320,):
            pass
    # 打印前 3 个 bias 值，便于人工比对
    print("     bias[:3] =", biases[:3])