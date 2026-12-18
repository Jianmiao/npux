"""诊断：用「同样的权重」按自然序+锚点重打 c2，看与原 ConstIO 相差多少字节。

若位置正确，重打后应当几乎逐字节相同（只有 f16 舍入）；差得多说明写错了地方。
"""
from __future__ import annotations

import json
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

CKPT = (r"D:\ComfyUI_windows_portable_python\ComfyUI\models\checkpoints\x")  # placeholder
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
d = json.load(open(os.path.join(ROOT, "artifacts", "layout",
                                "in1_res_c2_weight_chan_135x240.json"), encoding="utf8"))
anchors = d["anchors"]

w = mod.c2.weight.detach().numpy().astype(np.float16)
wv = w.transpose(0, 2, 3, 1).reshape(320, -1)
buf = bytearray(ci)
arr = np.frombuffer(buf, dtype="<f2")
for o in range(320):
    b = anchors[o] // 2
    arr[b:b + 2880] = wv[o]

a = np.frombuffer(ci, dtype="<f2")
diff = np.flatnonzero(a != arr)
print("重打后不同字节数 %d / %d（%.4f%%）" % (diff.size, a.size, 100 * diff.size / a.size))
if diff.size:
    print("差异位置（字节）前 10:", [int(x) * 2 for x in diff[:10]])
    print("差异位置范围（字节）: %d ~ %d" % (int(diff.min()) * 2, int(diff.max()) * 2))
    # 差异是否落在锚点区间内
    print("锚点区间: %d ~ %d" % (min(anchors), max(anchors) + 5760))