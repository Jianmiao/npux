"""把某个通道某平面的落点压成「段」：(起始 k, 起始相对偏移, 长度)。"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def segments(m, plane, cin=320):
    segs = []
    cur = None
    for k in range(cin):
        v = m["%d,%d" % (plane, k)]
        off = v[0] if isinstance(v, list) else v
        if cur and off == cur[1] + (k - cur[0]) * 2:
            cur[3] += 1
        else:
            cur = [k, off, k, 1]
            segs.append(cur)
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--tensor", default="c1.weight")
    ap.add_argument("--h", type=int, default=135)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--ch", type=int, nargs="+", default=[0, 1, 2, 3, 4, 40])
    ap.add_argument("--planes", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()

    p = os.path.join(ROOT, "artifacts", "layout",
                     "%s_%s_chan_%dx%d.json" % (a.seg, a.tensor.replace(".", "_"), a.h, a.w))
    d = json.load(open(p, encoding="utf8"))
    for ch in a.ch:
        an = d["anchors"][ch]
        print("ch=%-3d anchor=%-8d anchor%%64=%d anchor%%128=%d"
              % (ch, an, an % 64, an % 128))
        for pl in a.planes:
            segs = segments(d["chans"][str(ch)], pl)
            print("  p%d: " % pl + "  ".join("[k%d+%d @%d]" % (s[0], s[3], s[1]) for s in segs))


if __name__ == "__main__":
    main()