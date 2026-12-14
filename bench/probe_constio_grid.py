"""最后一块：列方向 80 槽/列的偏移如何在两个轴上耦合。

已知：
    off = 2560*c + slot(r) + shift
    slot(r) 已完全解出（512 行组内四段式）
    shift   在 r=0 时等于 (80c) % 256，在 r=1162 时又会少 256
本探针扫 r ∈ 若干代表行 × c = 0..15，把 shift 的周期看出来。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import sec_range, compile_with  # noqa: E402
from probe_constio_dense_map import load_real  # noqa: E402

RS = [0, 300, 511, 512, 1015, 1162, 1527, 2048, 2559]


def slot(r):
    q, r0 = divmod(r, 512)
    if r0 < 240:
        d = r0
    elif r0 < 256:
        d = r0 + 272
    elif r0 < 488:
        d = r0 + 8
    else:
        d = r0 - 248
    return 528 * q + d


def main():
    target = "w_z"
    real = load_real()
    W = real[target].copy()
    probes = [(r, c) for r in RS for c in range(16)]
    vals = [4096 + 4 * k for k in range(len(probes))]
    assert all(np.float16(v).astype(np.float32) == v for v in vals)

    Wp = W.copy()
    for (r, c), v in zip(probes, vals):
        Wp[r, c] = v
    bA = compile_with(dict(real))
    o, s = sec_range(bA, ".data.ConstIO")
    wp = dict(real)
    wp[target] = Wp
    bB = compile_with(wp)
    A = np.frombuffer(bA[o:o + s], np.uint16)
    Bb = np.frombuffer(bB[o:o + s], np.uint16)
    diff = np.flatnonzero(A != Bb)
    v2c = {np.float16(v).view(np.uint16): p for p, v in zip(probes, vals)}
    got = {}
    for p in diff:
        coord = v2c.get(int(Bb[p]))
        if coord is not None:
            got.setdefault(coord, []).append(int(p))
    base = got[(0, 0)][0]
    print(f"差异 {diff.size} / {len(probes)}\n")
    print(f"{'r':<7}{'slot':<7}" + "".join(f"c{c:<5}" for c in range(16)))
    for r in RS:
        row = []
        for c in range(16):
            v = got.get((r, c))
            if not v:
                row.append("  --  ")
                continue
            sh = (v[0] - base) - 2560 * c - slot(r)
            row.append(f"{sh:<6}")
        print(f"{r:<7}{slot(r):<7}" + "".join(row))
    print("\n（表内数字 = shift，应等于 (80c)%256 或它减 256）")


if __name__ == "__main__":
    main()