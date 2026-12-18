"""ConstIO 形状依赖的形态学：头部是什么、c1/c2 是否被复制。"""
from __future__ import annotations

import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from npux.diffusion import seg_compile as SC       # noqa: E402
from npux.diffusion.elf import Elf                 # noqa: E402
from npux.diffusion.segments import compile_segment  # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def build(h, w):
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    return compile_segment(mod, inames,
                           [torch.randn(1, 320, h, w), torch.randn(1, 1280)],
                           "float16")[0]


def hits(hay, needle, cap=32):
    out, i = [], hay.find(needle)
    while i >= 0 and len(out) < cap:
        out.append(i)
        i = hay.find(needle, i + 1)
    return out


def dump_head(tag, buf, n=128):
    print("--- %s 头 %d B ---" % (tag, n))
    for b in range(0, n, 32):
        chunk = buf[b:b + 32]
        hx = " ".join("%02x" % c for c in chunk)
        asc = "".join(chr(c) if 32 <= c < 127 else "." for c in chunk)
        print("%6d  %s  %s" % (b, hx, asc))


def main():
    a = Elf(build(8, 8)).data(".data.ConstIO")
    b = Elf(build(135, 240)).data(".data.ConstIO")
    dump_head("8x8", a)
    dump_head("135x240", b)

    # 逐窗口追 c1（区域起 856064，长 1843200）
    print("\nc1 采样窗口在两份里的落点：")
    base = 856064
    for k in range(8):
        off = base + k * 230400 + 97
        w = a[off:off + 12]
        print("  k=%d A@%d -> B%s" % (k, off, hits(b, w)[:4]))

    # c2（区域起 2705408）
    print("\nc2 采样窗口在两份里的落点：")
    base = 2705408
    for k in range(8):
        off = base + k * 230400 + 97
        w = a[off:off + 12]
        print("  k=%d A@%d -> B%s" % (k, off, hits(b, w)[:4]))


if __name__ == "__main__":
    main()