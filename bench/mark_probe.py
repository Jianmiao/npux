"""一次性标记探针：给定若干元素下标，各写一个互不相同的 f16 精确值，
一次编译即可读出「元素 → ConstIO 槽位」的对应关系。

用法：
  python bench/mark_probe.py in4_res c1.weight --n 32 --start 0 --stride 1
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


def marker(k):
    """互不相同、f16 精确可表示。"""
    return np.float16(0.0625 * (k + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg")
    ap.add_argument("param")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--dump", default=None, help="把两次 ConstIO 存成 .npy 前缀")
    ap.add_argument("--idx", default=None, help="显式元素下标，逗号分隔")
    a = ap.parse_args()

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    xs = inputs_for(mod, inames, a.h, a.w)

    base = compile_segment(mod, inames, xs, "float16")[0]
    ci0 = np.frombuffer(get_section(base, ".data.ConstIO"), np.uint8).copy()

    m2 = copy.deepcopy(mod)
    p = m2.get_parameter(a.param)
    flat = p.data.reshape(-1)
    idx = [int(t) for t in a.idx.split(",")] if a.idx else [a.start + k * a.stride for k in range(a.n)]
    vals = [marker(k) for k in range(len(idx))]
    for i, v in zip(idx, vals):
        flat[i] = float(v)

    bl = compile_segment(m2, inames, xs, "float16")[0]
    ci1 = np.frombuffer(get_section(bl, ".data.ConstIO"), np.uint8).copy()

    if a.dump:
        np.save(a.dump + "_ci0.npy", ci0)
        np.save(a.dump + "_ci1.npy", ci1)
        np.save(a.dump + "_idx.npy", np.array(idx, np.int64))
        np.save(a.dump + "_vals.npy", np.array(vals, np.float16))

    ch = np.flatnonzero(ci0 != ci1)
    slots = np.unique(ch // 2)
    arr1 = np.frombuffer(ci1, "<f2")
    print("变化字节 %d，覆盖槽 %d" % (ch.size, slots.size))
    hits = []
    for k, (i, v) in enumerate(zip(idx, vals)):
        m = slots[arr1[slots] == v]
        hits.append((i, float(v), m.tolist()))
        print("  元素 %-7d 值 %-8.4f → %s" % (i, float(v), m[:4].tolist()))
    ps = [m[0] for _, _, m in hits if m]
    if len(ps) > 2:
        d = np.diff(ps)
        print("槽位序列：", ps[:16])
        print("相邻差：", d[:15].tolist())


if __name__ == "__main__":
    main()