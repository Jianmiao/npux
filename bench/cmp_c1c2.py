"""对比 c1 / c2 的通道内结构：是同一套相对布局吗？"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda t: os.path.join(ROOT, "artifacts", "layout", "in1_res_%s_chan_135x240.json" % t)


def load(t):
    d = json.load(open(P(t), encoding="utf8"))
    return d["anchors"], d["chans"]


a1, c1 = load("c1_weight")
a2, c2 = load("c2_weight")
print("c1 锚点[0..4]", a1[:5])
print("c2 锚点[0..4]", a2[:5])

for ch in (0, 1, 160):
    for tag, a, c in (("c1", a1, c1), ("c2", a2, c2)):
        m = c[str(ch)]
        row = [m["0,%d" % k] for k in range(8)]
        row = [r[0] if isinstance(r, list) else r for r in row]
        print("%s ch%-3d 平面0 前8个: %s" % (tag, ch, ["%d(+%d)" % (a[ch], x) for x in row]))

# c2 每通道 3 个候选：看同一元素的多落点差
m = c2["0"]
print("\nc2 ch0 元素多落点统计：")
multi = [v for v in m.values() if isinstance(v, list) and len(v) > 1]
print("  多落点元素 %d / %d" % (len(multi), len(m)))
if multi:
    print("  样例:", multi[:3])

# 通道内偏移是否与 c1 完全相同（同一锚点基准下的相对差）
same = 0
tot = 0
for ch in range(0, 320, 37):
    for pl in range(9):
        for k in range(0, 320, 29):
            v1 = c1[str(ch)]["%d,%d" % (pl, k)]
            v2 = c2[str(ch)]["%d,%d" % (pl, k)]
            v1 = v1[0] if isinstance(v1, list) else v1
            v2 = v2[0] if isinstance(v2, list) else v2
            tot += 1
            same += int(a1[ch] + v1 == a2[ch] + v2)
print("\nc1/c2 绝对坐标相同比例：%d/%d" % (same, tot))