import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

d = json.load(open(r"artifacts\layout\in4_res_align.json", encoding="utf-8"))
for name in ("c1.weight", "emb.weight", "skip.weight"):
    e = d[name]
    n = e["size"]
    cov = np.zeros(n, bool)
    for (i, c, L) in e["segs"]:
        cov[i:i + L] = True
    miss = np.flatnonzero(~cov)
    print("%-12s 未覆盖 %d，首 12 个下标 %s" % (name, miss.size, miss[:12].tolist()))
    if miss.size:
        gaps = np.diff(miss)
        u, cnt = np.unique(gaps, return_counts=True)
        print("   未覆盖下标间隔分布（前 6）：", list(zip(u[:6].tolist(), cnt[:6].tolist())))
        # 每段未覆盖的起点
        starts = miss[np.r_[True, gaps > 1]]
        print("   未覆盖块数 %d，前 8 块起点 %s" % (starts.size, starts[:8].tolist()))