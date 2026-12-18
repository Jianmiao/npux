"""细看 emb.weight 在 ConstIO 里的真实排布：行 0 在 base=219376，行距 1320，部分命中。
以及 n1.weight（γ）真实跨度。
"""
from __future__ import annotations

import os
import sys
from collections import Counter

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


def runs(mask):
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
    blob = compile_segment(mod, inames,
                           [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)], "float16")[0]
    ci = get_section(blob, ".data.ConstIO")
    bits = np.frombuffer(ci, "<f2").view(np.uint16)
    ew = np.float16(dict(mod.named_parameters())["emb.weight"].detach().numpy()).astype(np.float16)
    ew_bits = ew.view(np.uint16)

    # 行 0 命中分布
    base = 219376
    row = ew_bits[0]
    eq = bits[base:base + 1280] == row
    print("行0 base=%d 命中 %d/1280" % (base, eq.sum()))
    print("  命中区段（相对行首, 长度）：%s" % runs(eq)[:20])

    # 试着按 stride 1320 铺 320 行，统计每行命中数
    stride = 1320
    tot = 0
    per = []
    for r in range(320):
        s = base + stride * r
        if s + 1280 > bits.size:
            break
        e = int((bits[s:s + 1280] == ew_bits[r]).sum())
        per.append(e)
        tot += e
    print("按 stride=%d 铺行：合计命中 %d / %d，逐行 %s"
          % (stride, tot, 320 * 1280, Counter(per).most_common(5)))
    print("  前 6 行命中：%s" % per[:6])

    # 命中位置是否都在某个固定列块
    colhit = np.zeros(1280, int)
    for r in range(320):
        s = base + stride * r
        if s + 1280 > bits.size:
            break
        colhit += (bits[s:s + 1280] == ew_bits[r])
    print("按列汇总命中（每列多少行命中）：前 8 %s ... 后 8 %s"
          % (colhit[:8].tolist(), colhit[-8:].tolist()))
    print("  列命中分布：%s" % Counter(colhit.tolist()).most_common(6))
    blk = [int(colhit[i:i + 40].sum()) for i in range(0, 1280, 40)]
    print("  每 40 列命中合计：%s" % blk)

    # γ 跨度：找出所有 f16 精确等于 γ 的位置
    g = np.float16(dict(mod.named_parameters())["n1.weight"].detach().numpy()).view(np.uint16)
    print("\nn1.weight 的 320 个 f16 位模式在 ConstIO 中首次出现位置（前 20）：")
    first = []
    for i in range(320):
        l = np.flatnonzero(bits == g[i])
        first.append(int(l[0]) if l.size else -1)
    print("  %s" % first[:20])
    print("  最小 %d 最大 %d" % (min(first), max(first)))


if __name__ == "__main__":
    main()