"""钉死行方向 B(r) 的组间偏置。

已知 off = i + A(c) + B(r)，i 为行主序下标：
    A(c) = (80c) % 256            （已验证 c=300/3644/4095）
    B(r)  = g(r) - r + shift(q)   （g 为 512 行一组、528 槽的段内三段式）
本探针在 5 个行组上取同一组内位置 r0，看 shift(q) 到底怎么变。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import sec_range, compile_with  # noqa: E402
from probe_constio_dense_map import load_real  # noqa: E402


def g(r):
    q, r0 = divmod(r, 512)
    if r0 < 256:
        d = r0
    elif r0 < 504:
        d = r0 + 8
    else:
        d = r0 - 248
    return 528 * q + d


R0S = [0, 138, 300, 503, 511]
CS = [0, 1024]


def main():
    target = "w_z"
    real = load_real()
    R, C = real[target].shape
    W = real[target].copy()

    probes = []
    for q in range(5):
        for r0 in R0S:
            r = 528 * 0 + 512 * q + r0
            for c in CS:
                probes.append((r, c))
    vals = [int(8192 + 8 * k) for k in range(len(probes))]
    # 保证 f16 精确：8192..16384 区间 ulp=8，超过后 ulp=16，改用 4096 起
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
    print(f"差异 {diff.size} / 探针 {len(probes)}，base={base}\n")
    print(f"{'r':<7}{'c':<7}{'i':<12}{'off':<12}{'δ':<8}{'A(c)':<7}{'B(r)':<8}{'g-r':<8}{'shift'}")
    for (r, c) in probes:
        v = got.get((r, c))
        if not v:
            print(f"{r:<7}{c:<7}未命中")
            continue
        i = r + 2560 * c
        off = v[0] - base
        delta = off - i
        Ac = (80 * c) % 256
        Br = delta - Ac
        gr = g(r) - r
        print(f"{r:<7}{c:<7}{i:<12}{off:<12}{delta:<8}{Ac:<7}{Br:<8}{gr:<8}{Br - gr}")


if __name__ == "__main__":
    main()