"""检验落点数据是否为「原始权重 × 逐通道系数」（GN 折叠）。

用法：python bench/fold_probe.py in4_res c1.weight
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
    blob = compile_segment(mod, inames, xs, "float16")[0]
    ci0 = np.frombuffer(get_section(blob, ".data.ConstIO"), np.uint8).copy()

    m2 = copy.deepcopy(mod)
    m2.get_parameter(a.param).data.add_(3.0)
    bl = compile_segment(m2, inames, xs, "float16")[0]
    ci1 = np.frombuffer(get_section(bl, ".data.ConstIO"), np.uint8).copy()

    ch = np.flatnonzero(ci0 != ci1) // 2
    start = int(ch.min())
    w = np.asarray(mod.get_parameter(a.param).detach().numpy(), np.float32)
    n = w.size
    got = np.frombuffer(ci0, "<f2", n, start * 2).astype(np.float32)
    ref = w.reshape(-1)

    m = np.abs(ref) > 1e-3
    r = got[m] / ref[m]
    print("有效样本 %d / %d" % (int(m.sum()), n))
    print("比值：中位 %.5f 均值 %.5f 标准差 %.5f" % (np.median(r), r.mean(), r.std()))
    rr = np.round(r, 3)
    u, c = np.unique(rr, return_counts=True)
    top = np.argsort(-c)[:6]
    print("最常见比值（取整到 0.001）：", list(zip(u[top].tolist(), c[top].tolist())))
    print("比值独占比例 %.4f" % (c[top[0]] / r.size))
    # 线性相关
    cc = np.corrcoef(got[m], ref[m])[0, 1]
    print("线性相关 %.6f" % cc)


if __name__ == "__main__":
    main()