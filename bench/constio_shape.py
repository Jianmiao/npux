"""ConstIO 为什么随分辨率变大：权重是否被复制/重排。"""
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


def find_all(hay, needle):
    out, i = [], hay.find(needle)
    while i >= 0:
        out.append(i)
        i = hay.find(needle, i + 1)
    return out


def main():
    a = Elf(build(8, 8)).data(".data.ConstIO")
    b = Elf(build(135, 240)).data(".data.ConstIO")
    print("ConstIO: 8x8=%d  135x240=%d  ratio=%.3f"
          % (len(a), len(b), len(b) / len(a)))
    print("公共前缀长度:", next((i for i in range(min(len(a), len(b)))
                                if a[i] != b[i]), min(len(a), len(b))))

    # 用 c1 / c2 / emb 的若干窗口在两份里数出现次数
    for tag, off in [("c1", 856064), ("c2", 2705408), ("emb", 30720)]:
        w = a[off:off + 24]
        print("%s 窗口 @%d : A 命中 %s   B 命中 %s"
              % (tag, off, find_all(a, w)[:4], find_all(b, w)[:8]))

    # c1 首个平面整段：0..1024 字节
    w = a[856064:856064 + 256]
    ha, hb = find_all(a, w), find_all(b, w)
    print("c1 首 256B: A %s  B %s" % (ha[:6], hb[:10]))
    if len(hb) >= 2:
        print("B 内相邻副本间距:", [hb[i + 1] - hb[i] for i in range(len(hb) - 1)][:8])


if __name__ == "__main__":
    main()