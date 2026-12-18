"""定位单个大权重在 ConstIO 的落点结构（只编 2 次）。

用法：python bench/locate_param2.py <seg> <param>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from safetensors import safe_open

from npux.diffusion import seg_compile as SC
from npux.diffusion.segments import compile_segment
from npux.diffusion.constio import get_section
from bench.learn_seg import CKPT, inputs_for


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg")
    ap.add_argument("param")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    xs = inputs_for(mod, inames, a.h, a.w)

    base = compile_segment(mod, inames, xs, "float16")[0]
    ci0 = np.frombuffer(get_section(base, ".data.ConstIO"), np.uint8).copy()

    import copy
    m2 = copy.deepcopy(mod)
    p = m2.get_parameter(a.param)
    p.data.add_(3.0)
    bl = compile_segment(m2, inames, xs, "float16")[0]
    ci1 = np.frombuffer(get_section(bl, ".data.ConstIO"), np.uint8).copy()

    ch = np.flatnonzero(ci0 != ci1)
    print("ConstIO 长度 %d，变化字节 %d" % (ci0.size, ch.size))
    if ch.size == 0:
        return
    # 合并成值槽（16 B 对齐）
    slots = np.unique(ch // 2)
    print("变化 f16 值槽 %d，起 %d 止 %d" % (slots.size, slots[0], slots[-1]))
    d = np.diff(slots)
    vals, cnts = np.unique(d, return_counts=True)
    print("槽间距直方图（前 8）：", list(zip(vals[:8].tolist(), cnts[:8].tolist())))
    # 每 64 槽一块，看块内密度
    b0 = slots[:64]
    print("前 64 槽：", b0.tolist()[:32])
    print("前 64 槽间距：", np.diff(b0).tolist()[:31])


if __name__ == "__main__":
    main()