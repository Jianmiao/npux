"""对每个参数做「扰动 → 重新编译 → 对比 blob」，用差集直接指出它被写到哪。

这是定位折叠参数（GN 的 γ/β、conv bias）最硬的证据：
ConstIO 变了 → 位置就在差集里；ConstIO 没变 → 参数被写进了别的段（或真的折叠了）。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section, sections         # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def ranges(mask):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    out, s = [], idx[0]
    for c in cut:
        out.append((int(s), int(idx[c] - s + 1)))
        s = idx[c + 1]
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
    bci = get_section(base, ".data.ConstIO")
    secs0 = sections(base)
    print("blob %d B，段：%s" % (len(base), {k: v[1] for k, v in secs0.items()}))

    for name in [n for n, _ in mod.named_parameters()]:
        import copy
        m2 = copy.deepcopy(mod)
        with torch.no_grad():
            m2.get_parameter(name).add_(3.0)
        bl = compile_segment(m2, inames, xs, "float16")[0]
        ci = get_section(bl, ".data.ConstIO")
        same_len = len(ci) == len(bci)
        print("\n=== %s（blob %d B，ConstIO %d B，同长 %s）"
              % (name, len(bl), len(ci), same_len))
        if same_len:
            d = np.frombuffer(ci, np.uint8) != np.frombuffer(bci, np.uint8)
            rs = ranges(d)
            print("  ConstIO 差异 %d B，%d 段：%s"
                  % (int(d.sum()), len(rs), rs[:8]))
        else:
            print("  ConstIO 长度变了 → 结构对常量敏感，无法按偏移比")
        # 其他段是否也变
        s2 = sections(bl)
        for k in s2:
            if k == ".data.ConstIO":
                continue
            a = get_section(base, k)
            b = get_section(bl, k)
            if len(a) != len(b):
                print("  段 %s 长度 %d→%d" % (k, len(a), len(b)))
            elif a != b:
                print("  段 %s 内容变化 (%d B)" % (k, len(a)))


if __name__ == "__main__":
    main()