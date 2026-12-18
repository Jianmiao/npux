"""把布局看成「值序 -> 槽位」的置换，找出所有偏离恒等的位置块。"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c1.weight")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--max", type=int, default=30)
    a = ap.parse_args()

    p = os.path.join(ROOT, "artifacts", "layout",
                     "%s_%s_chan_%dx%d.json" % (a.seg, a.tensor.replace(".", "_"), a.h, a.w))
    d = json.load(open(p, encoding="utf8"))
    anchors = d["anchors"]
    chans = d["chans"]
    O = len(anchors)
    N = O * 2880

    slot = [None] * N
    for o in range(O):
        m = chans[str(o)]
        base = anchors[o]
        for pl in range(9):
            for k in range(320):
                v = m["%d,%d" % (pl, k)]
                off = base + (v[0] if isinstance(v, list) else v)
                slot[o * 2880 + pl * 320 + k] = off
    lo = min(x for x in slot if x is not None)
    hi = max(x for x in slot if x is not None)
    print("N=%d  span=%d  应为 %d" % (N, hi - lo, 2 * N))

    norm = [(x - lo) // 2 for x in slot]
    # 通道旋转：找 norm[0] 对应哪个通道起点
    rot = None
    for r in range(O):
        if norm[r * 2880] == 0:
            rot = r
            break
    print("通道旋转起点 o=%s" % rot)

    def j(i):
        return (i - (rot or 0) * 2880) % N

    bad = [i for i in range(N) if norm[i] != j(i)]
    print("偏离恒等的值 %d 个（%.2f%%）" % (len(bad), 100 * len(bad) / N))
    # 压成连续块
    blocks = []
    for i in bad:
        if blocks and i == blocks[-1][1] + 1:
            blocks[-1][1] = i
        else:
            blocks.append([i, i])
    print("偏离块数 %d" % len(blocks))
    for s, e in blocks[:a.max]:
        print("  值 %d..%d (长 %d) -> 槽 %d..%d  位移 %d"
              % (s, e, e - s + 1, norm[s], norm[e], norm[s] - j(s)))
    if len(blocks) > a.max:
        print("  ... 其余 %d 块" % (len(blocks) - a.max))
    lens = sorted({e - s + 1 for s, e in blocks})
    print("块长分布:", lens[:10], "共", len(lens), "种")


if __name__ == "__main__":
    main()