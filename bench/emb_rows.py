"""从 emb_map.npy 归纳行起点/行内结构。"""
from __future__ import annotations

import os
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pos = np.load(os.path.join(ROOT, "artifacts", "layout", "emb_map.npy"))
R, C = pos.shape
starts = np.array([pos[r][pos[r] >= 0].min() if (pos[r] >= 0).any() else -1
                   for r in range(R)])
order = np.argsort(starts)
print("行起点（按数值排序后对应行号）：")
print("  " + " ".join("%d:%d" % (r, starts[r]) for r in order[:12]))
print("  " + " ".join("%d:%d" % (r, starts[r]) for r in order[-6:]))
print("行号顺序是否等于起点顺序：%s" % np.array_equal(order, np.arange(R)))
d = np.diff(starts)
print("行距分布 %s" % Counter(d.tolist()).most_common(8))
print("起点模 1320 的分布：%s" % Counter((starts % 1320).tolist()).most_common(6))
print("起点模 1280 的分布：%s" % Counter((starts % 1280).tolist()).most_common(6))

# 行内连续段：每行有几个连续段
segs = []
for r in range(R):
    p = pos[r]
    s = np.sort(p[p >= 0])
    n = 1 + int((np.diff(s) != 1).sum())
    segs.append(n)
print("每行连续段数分布：%s" % Counter(segs).most_common(6))

# 行 0 与行 160 的列→位置 精确式
for r in (0, 1, 160, 161, 319):
    p = pos[r]
    print("行 %-4d 起点 %-7d 终点 %-7d 连续段数 %d 前4 %s"
          % (r, p[p >= 0].min(), p.max(), segs[r], p[:4].tolist()))