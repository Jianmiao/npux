"""单点核对：验证 (r,c) 在不同量级上的真实落点，排除批量注入带来的干扰。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import sec_range, compile_with  # noqa: E402
from probe_constio_dense_map import load_real, probe_map, sentinels  # noqa: E402

PROBES = [(0, 0), (0, 300), (1162, 300), (0, 3644), (1162, 3644), (2559, 4095), (0, 4095)]


def main():
    target = "w_z"
    real = load_real()
    bA = compile_with(dict(real))
    rng = sec_range(bA, ".data.ConstIO")
    vals = [65504.0] + sentinels(len(PROBES) - 1)
    W = real[target].copy()
    Wp = W.copy()
    for (r, c), v in zip(PROBES, vals):
        Wp[r, c] = v
    wp = dict(real)
    wp[target] = Wp
    bB = compile_with(wp)
    o, s = rng
    A = np.frombuffer(bA[o:o + s], np.uint16)
    B = np.frombuffer(bB[o:o + s], np.uint16)
    diff = np.flatnonzero(A != B)
    v2c = {np.float16(v).view(np.uint16): p for p, v in zip(PROBES, vals)}
    got = {}
    for p in diff:
        coord = v2c.get(int(B[p]))
        if coord is not None:
            got.setdefault(coord, []).append(int(p))
    print(f"差异 {diff.size} / 探针 {len(PROBES)}\n")
    base = got[(0, 0)][0]
    print(f"(0,0) = {base}")
    for p in PROBES:
        v = got.get(p)
        if not v:
            print(f"  {str(p):<14} 未命中")
        else:
            print(f"  {str(p):<14} {v}   相对 (0,0) = {[x - base for x in v]}")


if __name__ == "__main__":
    main()