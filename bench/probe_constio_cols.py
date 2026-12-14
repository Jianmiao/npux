"""差分定位（第五步）：扫列方向，r=0、c=0..255 全打一遍。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import sec_range, compile_with  # noqa: E402
from probe_constio_dense_map import load_real, probe_map  # noqa: E402


def main():
    target = "w_z"
    real = load_real()
    bA = compile_with(dict(real))
    rng = sec_range(bA, ".data.ConstIO")

    probes = [(0, c) for c in range(256)]
    t = probe_map(real, target, probes, bA, rng)
    base = t[(0, 0)][0]
    print(f"base = {base}\n")

    off = [t[(0, c)][0] - base if (0, c) in t else None for c in range(256)]
    miss = [c for c in range(256) if off[c] is None]
    if miss:
        print(f"未命中列: {miss}")

    print("c : off : off/2560")
    for c in range(256):
        if off[c] is None:
            continue
        print(f"{c:<5}{off[c]:<9}{off[c] / 2560:.4f}")

    print("\n=== 相邻差 ===")
    prev = None
    runs = {}
    for c in range(256):
        if off[c] is None:
            continue
        if prev is not None:
            d = off[c] - prev
            runs.setdefault(d, []).append(c)
        prev = off[c]
    for d, cs in sorted(runs.items(), key=lambda kv: -len(kv[1])):
        print(f"  步长 {d:<6} 出现 {len(cs):<4} 次  例: c={cs[:8]}")


if __name__ == "__main__":
    main()