"""用「字节级对齐」直接求权重 → ConstIO 的落点段表，绕过分配器逆向。

核心：布局只与 shape 有关、与数值无关。因此用模板 blob 里的常数区
和模板权重做一次长匹配，得到 (权重槽偏移, 落点槽偏移, 长度) 段表；
之后任何同 shape 的新权重都按同一段表拷贝即可。

用法：
  python bench/align_map.py in4_res --ci artifacts\layout\in4_c1b_ci0.npy --out artifacts\layout\in4_res_align.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from safetensors import safe_open

from npux.diffusion import seg_compile as SC
from bench.learn_seg import CKPT

W = 8  # 匹配窗口（槽）


def build_index(reg):
    idx = {}
    for p in range(0, reg.size - W, W):
        k = reg[p:p + W].tobytes()
        idx.setdefault(k, []).append(p)
    return idx


def align(reg, w, idx):
    n, N = w.size, reg.size
    segs, i, prev_end = [], 0, None
    while i <= n - W:
        best = None
        if prev_end is not None and prev_end + W <= N and np.array_equal(reg[prev_end:prev_end + W], w[i:i + W]):
            L = W
            while i + L < n and prev_end + L < N and reg[prev_end + L] == w[i + L]:
                L += 1
            best = (prev_end, L)
        if best is None:
            for c in idx.get(w[i:i + W].tobytes(), [])[:16]:
                L = W
                while i + L < n and c + L < N and reg[c + L] == w[i + L]:
                    L += 1
                if best is None or L > best[1]:
                    best = (c, L)
        if best is None:
            i += 1
            continue
        c, L = best
        if segs and segs[-1][0] + segs[-1][2] == i and segs[-1][1] + segs[-1][2] == c:
            segs[-1][2] += L
        else:
            segs.append([i, c, L])
        i += L
        prev_end = c + L
    return segs


def second_pass(reg, w, segs, positions, counts, N):
    """把第一遍没覆盖到的短段（多为 8~64 长的碎片）单独再对一次。"""
    n = w.size
    cov = np.zeros(n, bool)
    for (i, c, L) in segs:
        cov[i:i + L] = True
    miss = np.flatnonzero(~cov)
    if miss.size == 0:
        return segs, 0
    starts = miss[np.r_[True, np.diff(miss) > 1]]
    extra, fail = [], 0
    for s in starts:
        e = s
        while e < n and not cov[e]:
            e += 1
        seg_w = w[s:e]
        L = int(seg_w.size)
        if L < 4:
            continue
        j = int(np.argmin([counts.get(float(v), N) for v in seg_w]))
        ps = positions(seg_w[j]) - j
        ps = ps[(ps >= 0) & (ps + L <= N)]
        found = None
        for p in ps:
            if np.array_equal(reg[p:p + L], seg_w):
                found = int(p)
                break
        if found is None:
            fail += 1
        else:
            extra.append([int(s), found, L])
            cov[s:e] = True
    return sorted(segs + extra, key=lambda x: x[0]), fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg")
    ap.add_argument("--ci", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--minlen", type=int, default=64)
    a = ap.parse_args()

    reg = np.frombuffer(np.load(a.ci), "<f2").copy()
    print("ConstIO 槽数 %d" % reg.size)
    idx = build_index(reg)
    print("索引键 %d" % len(idx))
    order = np.argsort(reg, kind="stable")
    sr = reg[order]
    vals, cnts = np.unique(reg, return_counts=True)
    counts = {float(v): int(c) for v, c in zip(vals, cnts)}

    def positions(v):
        lo = int(np.searchsorted(sr, v, "left"))
        hi = int(np.searchsorted(sr, v, "right"))
        return order[lo:hi]

    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == a.seg)
        mod, _ = SC.build(f, seg, None, torch.float32)

    out, tot_cov = {}, 0
    for name, p in mod.named_parameters():
        arr = p.detach().numpy()
        cands = [("flat", np.float16(arr).reshape(-1))]
        if arr.ndim == 4:
            cands.append(("ohwc", np.float16(arr).transpose(0, 2, 3, 1).reshape(-1)))
            cands.append(("hwco", np.float16(arr).transpose(2, 3, 1, 0).reshape(-1)))
            cands.append(("hwo c", np.float16(arr).transpose(2, 3, 0, 1).reshape(-1)))
        best = None
        for tag, w in cands:
            segs = [s for s in align(reg, w, idx) if s[2] >= a.minlen]
            segs, fail = second_pass(reg, w, segs, positions, counts, reg.size)
            segs = [s for s in segs if s[2] >= 4]
            cov = sum(s[2] for s in segs)
            if best is None or cov > best[2]:
                best = (tag, segs, cov, w.size)
        tag, segs, cov, size = best
        tot_cov += cov
        out[name] = {"order": tag, "size": int(size), "segs": segs}
        print("  %-14s %-6s 元素 %-8d 段 %-4d 覆盖 %d (%.1f%%)"
              % (name, tag, size, len(segs), cov, 100.0 * cov / size))

    allp = sum(np.float16(p.detach().numpy()).size for p in mod.parameters())
    print("总覆盖 %d / %d = %.2f%%" % (tot_cov, allp, 100.0 * tot_cov / allp))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f)
        print("已写 %s" % a.out)


if __name__ == "__main__":
    main()