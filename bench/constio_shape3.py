"""ConstIO 形状依赖量化：描述符表长度 + c1/c2 复制次数与重排。"""
from __future__ import annotations

import os
import struct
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


def desc_run(buf):
    """从 0 开始走 16 B 描述符，返回 (条数, 首地址, 末地址)。"""
    n, off0 = 0, None
    while n * 16 + 16 <= len(buf):
        o, marker, scale, _ = struct.unpack_from("<IIff", buf, n * 16)
        if marker != 0x00FFFFFF or abs(scale - 1.0) > 1e-6:
            break
        if off0 is None:
            off0 = o
        n += 1
    return n, off0


def hits(hay, needle, cap=64):
    out, i = [], hay.find(needle)
    while i >= 0 and len(out) < cap:
        out.append(i)
        i = hay.find(needle, i + 1)
    return out


def main():
    a = Elf(build(8, 8)).data(".data.ConstIO")
    b = Elf(build(135, 240)).data(".data.ConstIO")
    for tag, buf in (("8x8", a), ("135x240", b)):
        n, off0 = desc_run(buf)
        nxt = struct.unpack_from("<I", buf, n * 16)[0] if n * 16 + 4 <= len(buf) else -1
        print("%-8s 描述符连跑 %d 条 (16B), 首 payload=%d, 表止=%d, 下一条首字段=%d"
              % (tag, n, off0, n * 16, nxt))

    print("\nc1(起 856064 长 1843200) 32 窗口 × 64 B 在两份里的落点和复制次数：")
    base, span = 856064, 1843200
    for k in range(16):
        off = base + k * (span // 16) + 3
        w = a[off:off + 64]
        hb = hits(b, w)
        print("  A@%-8d -> B%s" % (off, hb[:4]))

    print("\nc2(起 2705408 长 1843200)：")
    base = 2705408
    for k in range(8):
        off = base + k * (span // 8) + 3
        w = a[off:off + 64]
        print("  A@%-8d -> B%s" % (off, hits(b, w)[:6]))


if __name__ == "__main__":
    main()