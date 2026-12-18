"""单元素扰动 → 差分，精确读出每个参数元素的落点字节。

比整向量扰动可靠：整向量扰动只能看到"哪些块被碰过"，单元素能直接读出块内偏移。
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                   # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")

PROBES = [
    ("n1.weight", (0,)), ("n1.weight", (1,)), ("n1.weight", (17,)),
    ("emb.weight", (0, 0)), ("emb.weight", (0, 1)), ("emb.weight", (1, 0)),
    ("emb.weight", (159, 0)), ("emb.weight", (160, 0)),
    ("c1.bias", (0,)), ("emb.bias", (0,)), ("n2.weight", (0,)),
]


def ranges(mask):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    out, s = [], idx[0]
    for i in range(1, idx.size):
        if idx[i] != idx[i - 1] + 1:
            out.append((int(s), int(idx[i - 1] - s + 1)))
            s = idx[i]
    out.append((int(s), int(idx[-1] - s + 1)))
    return out


def main():
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    xs = [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)]
    base = compile_segment(mod, inames, xs, "float16")[0]
    bci = np.frombuffer(get_section(base, ".data.ConstIO"), np.uint8)

    for name, idx in PROBES:
        m2 = copy.deepcopy(mod)
        with torch.no_grad():
            p = m2.get_parameter(name)
            p[idx] = p[idx] + 3.0
        bl = compile_segment(m2, inames, xs, "float16")[0]
        ci = np.frombuffer(get_section(bl, ".data.ConstIO"), np.uint8)
        if len(ci) != bci.size:
            print("%-12s %s → ConstIO 长度变化 %d→%d" % (name, idx, bci.size, len(ci)))
            continue
        d = ci != bci
        rs = ranges(d)
        print("%-12s %-9s → %d B 变化：%s" % (name, str(idx), int(d.sum()), rs[:6]))


if __name__ == "__main__":
    main()