"""γ 阵列（7648 起）的结构精确探针：逐元素扰动 + 原始字节 dump。"""
from __future__ import annotations

import copy
import os
import struct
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
    g = dict(mod.named_parameters())["n1.weight"].detach().numpy().reshape(-1)
    torch.manual_seed(0)
    xs = [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)]
    base = compile_segment(mod, inames, xs, "float16")[0]
    bci = np.frombuffer(get_section(base, ".data.ConstIO"), np.uint8)
    ci = get_section(base, ".data.ConstIO")

    print("7648 起 128 B：")
    print("  " + ci[7648:7776].hex(" "))
    print("  按 f16 解：%s" % np.frombuffer(ci[7648:7776], "<f2").tolist())
    print("  γ[0:16] = %s" % np.round(g[:16], 6).tolist())
    print("  γ 转 f16 = %s" % np.float16(g[:16]).tolist())

    for i in (0, 1, 2, 15, 16, 17, 31, 32, 33, 100, 319):
        m2 = copy.deepcopy(mod)
        with torch.no_grad():
            p = m2.get_parameter("n1.weight")
            p[i] = p[i] + 3.0
        bl = compile_segment(m2, inames, xs, "float16")[0]
        nci = np.frombuffer(get_section(bl, ".data.ConstIO"), np.uint8)
        d = nci != bci
        rs = ranges(d)
        delta = (rs[0][0] - 7648) if rs else None
        print("γ[%-3d] → %-22s 相对 %s" % (i, rs[:2], delta))


if __name__ == "__main__":
    main()