"""看 c2 单通道内部：偏移的连续段与跳变（判断是否每通道相位归零）。"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(t):
    d = json.load(open(os.path.join(ROOT, "artifacts", "layout",
                                   "in1_res_%s_chan_135x240.json" % t), encoding="utf8"))
    return d["anchors"], d["chans"]


def flat(v):
    return v[0] if isinstance(v, list) else v


for tag in ("c2_weight", "c1_weight"):
    a, c = load(tag)
    print("=== %s ===" % tag)
    for ch in (0, 1, 2):
        m = c[str(ch)]
        offs = [flat(m["%d,%d" % (0, k)]) for k in range(320)]
        # 找跳变
        breaks = [(k, offs[k] - offs[k - 1]) for k in range(1, 320) if offs[k] - offs[k - 1] != 2]
        print(" ch%-3d 平面0: 起点 %+d 终点 %+d  非连续点 %d 个：%s"
              % (ch, offs[0], offs[-1], len(breaks), breaks[:8]))
    # 平面之间
    m = c["0"]
    for pl in range(9):
        v0 = flat(m["%d,0" % pl])
        v1 = flat(m["%d,319" % pl])
        print(" ch0 平面%d: k0 %+d  k319 %+d" % (pl, v0, v1))
    print()