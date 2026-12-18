"""c2 全通道：带内候选是否自然序，逐通道统计。"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, "artifacts", "layout",
                                "in1_res_c2_weight_chan_135x240.json"), encoding="utf8"))
a, chans = d["anchors"], d["chans"]

bad = []
for ch in range(320):
    m = chans[str(ch)]
    okc = natc = 0
    for pl in range(9):
        for k in range(320):
            v = m["%d,%d" % (pl, k)]
            lst = v if isinstance(v, list) else [v]
            inb = [x for x in lst if 0 <= x < 5760]
            tgt = (pl * 320 + k) * 2
            okc += 1
            natc += (tgt in inb)
    if natc != okc:
        bad.append((ch, natc))
print("非自然序通道数:", len(bad))
print("前 12:", bad[:12])
# 锚点步长统计
steps = [a[i + 1] - a[i] for i in range(319)]
from collections import Counter
print("锚点步长分布:", Counter(steps).most_common(6))
print("通道 0 锚点 %d，末通道锚点 + 5760 = %d" % (a[0], a[319] + 5760))