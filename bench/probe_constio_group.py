"""把一整组 512 行（q=1，r=512..1023）全扫一遍，直接读出组内置换。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import sec_range, compile_with  # noqa: E402
from probe_constio_dense_map import load_real  # noqa: E402


def main():
    target = "w_z"
    real = load_real()
    W = real[target].copy()
    Q = 1
    lo = 512 * Q
    probes = [(r, 0) for r in range(lo, lo + 512)]
    vals = [4096 + 4 * k for k in range(512)]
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
    print(f"差异 {diff.size} / 探针 512，命中 {len(got)}")

    offs = {r: got[(r, 0)][0] for r in range(lo, lo + 512) if (r, 0) in got}
    base = offs[lo] - 0
    print(f"组起点 base = {base}\n")

    slot2r = {}
    for r, o_ in offs.items():
        slot2r[o_ - base] = r - lo
    print("槽位 → 组内行号（0..527）:")
    for sl in range(0, 528, 16):
        row = " ".join(f"{slot2r.get(sl + i, -1):>4}" for i in range(16))
        print(f"  slot {sl:<4} {row}")

    miss = [sl for sl in range(528) if sl not in slot2r]
    print(f"\n未覆盖槽位 {len(miss)} 个: {miss[:40]}")
    # 段结构摘要
    print("\n=== 段结构 ===")
    runs = []
    prev = None
    for sl in sorted(slot2r):
        r0 = slot2r[sl]
        if prev is None or r0 != prev + 1 or sl != prevsl + 1:
            runs.append([sl, sl, r0])
        else:
            runs[-1][1] = sl
        prev, prevsl = r0, sl
    for a, b, r0 in runs:
        print(f"  slot {a:>4}..{b:<4} ← r0 {r0:>4}..{r0 + (b - a):<4}  (步长一致)")


if __name__ == "__main__":
    main()