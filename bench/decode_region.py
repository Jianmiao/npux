"""离线解码：用「每 (out,tap) 一条 320 长连续 run」的结构，从 ConstIO 里
定位全部权重 run 的起始槽，并检验能否用线性公式描述。

思路：先算全局值频次；对每条 run 挑最稀有的那个元素做锚点，
用「值 → 位置表」直接取候选起点，再用 8 个分散元素容差复核。

用法：
  python bench/decode_region.py in4_res c1.weight --ci artifacts\layout\in4_c1b_ci0.npy
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from safetensors import safe_open

from npux.diffusion import seg_compile as SC
from bench.learn_seg import CKPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg")
    ap.add_argument("param")
    ap.add_argument("--ci", required=True)
    ap.add_argument("--tol", type=float, default=2e-3)
    a = ap.parse_args()

    ci = np.load(a.ci)
    reg = np.frombuffer(ci, "<f2").copy()
    N = reg.size
    print("ConstIO 槽数 %d" % N)

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, _ = SC.build(f, seg, None, torch.float32)
    w = np.asarray(mod.get_parameter(a.param).detach().numpy(), np.float16)
    o, c, kh, kw = w.shape
    taps = kh * kw

    vals, counts = np.unique(reg, return_counts=True)
    cnt = {float(v): int(n) for v, n in zip(vals, counts)}
    order = np.argsort(reg, kind="stable")
    sorted_reg = reg[order]

    def positions(v):
        lo = int(np.searchsorted(sorted_reg, v, "left"))
        hi = int(np.searchsorted(sorted_reg, v, "right"))
        return order[lo:hi]

    pos_map, miss = {}, 0
    head_len = min(256, c)
    smp = np.linspace(0, head_len - 1, min(8, head_len)).astype(int)
    tail = np.arange(head_len, c)
    for oi in range(o):
        for t in range(taps):
            run = w[oi, :, t // kw, t % kw].astype(np.float32)
            j = int(np.argmin([cnt.get(float(x), N) for x in run[:head_len]]))
            ps = positions(run[j]) - j
            ps = ps[(ps >= 0) & (ps + c + 8 <= N)]
            hit = None
            for p in ps:
                if np.max(np.abs(reg[p + smp].astype(np.float32) - run[smp])) > a.tol:
                    continue
                if tail.size and np.max(np.abs(
                        reg[p + 8 + tail].astype(np.float32) - run[tail])) > a.tol:
                    continue
                hit = int(p)
                break
            if hit is None:
                miss += 1
            else:
                pos_map[(oi, t)] = hit
        if oi % 64 == 0:
            print("  out %d：已解 %d 条" % (oi, len(pos_map)), flush=True)

    print("解出 %d / %d 条，未找到 %d" % (len(pos_map), o * taps, miss))
    if not pos_map:
        return
    base = pos_map[(0, 0)]
    print("base=%d" % base)
    for t in range(taps):
        print("   tap %d → +%d" % (t, pos_map.get((0, t), -1) - base))
    outs = sorted({k[0] for k in pos_map})
    d = [pos_map[(o2, 0)] - pos_map[(o1, 0)]
         for o1, o2 in zip(outs, outs[1:]) if (o1, 0) in pos_map and (o2, 0) in pos_map]
    print("out 步长前 12：", d[:12])

    res = np.array([v - base - 328 * (9 * k[0] + k[1]) for k, v in pos_map.items()])
    print("线性模型残差 min %d max %d 唯一值 %d" % (res.min(), res.max(), len(np.unique(res))))
    np.save(os.path.splitext(a.ci)[0].replace("_ci0", "") + "_posmap.npy",
            np.array([[k[0], k[1], v] for k, v in sorted(pos_map.items())], np.int64))
    print("posmap 已存")


if __name__ == "__main__":
    main()