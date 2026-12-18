"""判断连续块内部排列：一次性编 2 次，试多种顺序。

用法：python bench/order_probe.py in4_res c1.weight
"""
import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from safetensors import safe_open

from npux.diffusion import seg_compile as SC
from npux.diffusion.constio import get_section
from npux.diffusion.segments import compile_segment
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
    base_blob = compile_segment(mod, inames, xs, "float16")[0]
    ci0 = np.frombuffer(get_section(base_blob, ".data.ConstIO"), np.uint8).copy()

    m2 = copy.deepcopy(mod)
    m2.get_parameter(a.param).data.add_(3.0)
    bl = compile_segment(m2, inames, xs, "float16")[0]
    ci1 = np.frombuffer(get_section(bl, ".data.ConstIO"), np.uint8).copy()

    ch = np.flatnonzero(ci0 != ci1) // 2
    start = int(ch.min())
    w = mod.get_parameter(a.param).detach().numpy()
    n = w.size
    got = np.frombuffer(ci0, "<f2", n, start * 2)
    ref = np.float16(w)

    orders = {"flat(N,C,kh,kw)": ref.reshape(-1)}
    if ref.ndim == 4:
        o, c, kh, kw = ref.shape
        orders["N,kh,kw,C"] = ref.transpose(0, 2, 3, 1).reshape(-1)
        orders["C,kh,kw,N"] = ref.transpose(1, 2, 3, 0).reshape(-1)
        orders["kh,kw,C,N"] = ref.transpose(2, 3, 1, 0).reshape(-1)
        orders["kh,kw,N,C"] = ref.transpose(2, 3, 0, 1).reshape(-1)
        orders["C,N,kh,kw"] = ref.transpose(1, 0, 2, 3).reshape(-1)
    print("落点 start=%d 跨 %d 槽，参数元素 %d" % (start, ch.size, n))
    for k, v in orders.items():
        eq = int((np.asarray(v, np.float16) == got).sum())
        print("  %-14s 相符 %d / %d  (%.4f)" % (k, eq, n, eq / n))


if __name__ == "__main__":
    main()