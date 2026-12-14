"""差分定位（第四步）：钉死"块尾行"异常。

前三步得到：c=0 时 off(r) = r + 8 * floor(r / 256)，r=0..255 连续、r=2048..2303 连续，
但 r=511 / 1023 / 2047 三个"块最后一行"跑到了别处（263 / 791 / 1847）。
本探针在块边界附近逐行打点，确认是块尾重排还是偶发。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import sec_range  # noqa: E402
from probe_constio_dense_map import load_real, probe_map, sentinels  # noqa: E402

WINDOWS = [(252, 268), (504, 520), (1016, 1032), (2040, 2056)]


def main():
    target = "w_z"
    real = load_real()
    from probe_constio_diff import compile_with
    bA = compile_with(dict(real))
    rng = sec_range(bA, ".data.ConstIO")

    probes = []
    for lo, hi in WINDOWS:
        probes += [(r, 0) for r in range(lo, hi)]
    print(f"探针 {len(probes)} 个")
    t = probe_map(real, target, probes, bA, rng)
    base = t[(252, 0)][0] - 252
    print(f"\nbase(推断 r=0) = {base}\n")
    for lo, hi in WINDOWS:
        print(f"--- r {lo}..{hi-1} ---")
        for r in range(lo, hi):
            v = t.get((r, 0))
            if v is None:
                print(f"  r={r:<6} 无")
                continue
            off = v[0] - base
            pred = r + 8 * (r // 256)
            flag = "" if off == pred else f"   <== 偏离公式 {off - pred:+d}"
            print(f"  r={r:<6} off={off:<8} 公式={pred:<8}{flag}")

    print("\n=== 反查：被挤占的槽位里是谁 ===")
    off2r = {}
    for (r, c), v in t.items():
        off2r[v[0] - base] = r
    for lo, hi in WINDOWS:
        for r in range(lo, hi):
            pred = r + 8 * (r // 256)
            who = off2r.get(pred)
            if who != r:
                print(f"  槽位 {pred} (r={r} 应有的位置) 实际是 r={who}")


if __name__ == "__main__":
    main()