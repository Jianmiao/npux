"""把位移游程和边界对齐信息一起打出来，找错位的触发条件。"""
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
    ap.add_argument("--max", type=int, default=40)
    a = ap.parse_args()

    p = os.path.join(ROOT, "artifacts", "layout",
                     "%s_%s_chan_%dx%d.json" % (a.seg, a.tensor.replace(".", "_"), a.h, a.w))
    d = json.load(open(p, encoding="utf8"))
    anchors, chans = d["anchors"], d["chans"]
    O = len(anchors)
    N = O * 2880
    slot = [0] * N
    for o in range(O):
        m = chans[str(o)]
        base = anchors[o]
        for pl in range(9):
            for k in range(320):
                v = m["%d,%d" % (pl, k)]
                slot[o * 2880 + pl * 320 + k] = base + (v[0] if isinstance(v, list) else v)
    lo = min(slot)
    norm = [(x - lo) // 2 for x in slot]
    rot = next(r for r in range(O) if norm[r * 2880] == 0)
    jj = lambda i: (i - rot * 2880) % N  # noqa: E731

    runs = []
    cur = None
    for i in range(N):
        v = norm[i] - jj(i)
        if cur and cur[2] == v:
            cur[1] = i
        else:
            cur = [i, i, v]
            runs.append(cur)
    print("游程 %d 段（位移 0 的段不算），异常段：" % len(runs))
    bad = [r for r in runs if r[2] != 0]
    print("异常段 %d 段，位移取值 %s" % (len(bad), sorted({r[2] for r in bad})))
    print("\n前 %d 个异常段：" % a.max)
    print("  起        止        长      位移   起%%320  起%%64  起%%8192")
    for s, e, v in bad[:a.max]:
        print("  %-8d  %-8d  %-5d  %+4d   %-6d  %-5d  %d"
              % (s, e, e - s + 1, v, s % 320, s % 64, s % 8192))
    lens = {}
    for s, e, v in bad:
        lens[(e - s + 1, v)] = lens.get((e - s + 1, v), 0) + 1
    print("\n(长度, 位移) 分布:", sorted(lens.items())[:12])


if __name__ == "__main__":
    main()