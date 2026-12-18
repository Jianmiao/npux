"""分析逐通道布局：有几种结构、分别对应哪些通道、与对齐余数的关系。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c1.weight")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--plane", type=int, default=0)
    a = ap.parse_args()

    p = os.path.join(ROOT, "artifacts", "layout",
                     "%s_%s_chan_%dx%d.json" % (a.seg, a.tensor.replace(".", "_"), a.h, a.w))
    d = json.load(open(p, encoding="utf8"))
    anchors = d["anchors"]
    chans = d["chans"]
    O = len(anchors)

    def sig(o):
        m = chans[str(o)]
        out = []
        for k in range(320):
            v = m["%d,%d" % (a.plane, k)]
            out.append(v[0] if isinstance(v, list) else v)
        return tuple(out)

    groups = defaultdict(list)
    for o in range(O):
        groups[sig(o)].append(o)
    print("通道 %d，平面 %d 的结构种类：%d" % (O, a.plane, len(groups)))
    for i, (s, os_) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        print("  结构%d: %d 个通道  前几个 o=%s" % (i, len(os_), os_[:10]))
        print("        前 8 个相对偏移 %s" % (s[:8],))
        print("        首锚点 %d  锚点%%64=%s" %
              (anchors[os_[0]], sorted({anchors[o] % 64 for o in os_})))
        print("        o%%40=%s  o//40%%2=%s" %
              (sorted({o % 40 for o in os_}), sorted({o // 40 % 2 for o in os_})))

    # 结构编号与 o 的关系
    idx = {}
    for i, (s, os_) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        for o in os_:
            idx[o] = i
    print("\no -> 结构编号：")
    for r in range(0, min(160, O), 40):
        print("  o=%3d..%3d: %s" % (r, r + 39, [idx[o] for o in range(r, r + 40)]))

    # 锚点与结构的对应
    print("\n结构 vs 锚点%%64：")
    for i, (s, os_) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        print("  结构%d: %s" % (i, Counter(anchors[o] % 64 for o in os_)))
    print("\n结构 vs 锚点%%512：")
    for i, (s, os_) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        print("  结构%d: %s" % (i, sorted(Counter(anchors[o] % 512 for o in os_).items())))


if __name__ == "__main__":
    main()