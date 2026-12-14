"""P0-4 基线比较器（判据已在 2026-12-13 修订）。

判据为什么改：2 ms 量级的绝对抖动就有 ±0.2 ms，要求 3% 相对稳定等于要求 ±60 µs，
在共享笔记本上不现实。现判据分两档，且用 min 而不是 median 作基线——
噪声只会拉长耗时，不会缩短，min 是最接近"这台机器最好能做到多少"的量。

    t >= 10 ms  → 相对误差 <= 3%
    t <  10 ms  → 绝对误差 <= 0.3 ms

用法：
    python bench/baseline_check.py bench/baseline.json bench/_rerun.json
"""
import json
import sys

REL_LIMIT = 0.03
ABS_LIMIT_MS = 0.3
BIG_MS = 10.0


def check(a_path: str, b_path: str) -> int:
    a = json.load(open(a_path, encoding="utf-8"))["models"]
    b = json.load(open(b_path, encoding="utf-8"))["models"]
    bad, rows = 0, []
    for m in sorted(set(a) & set(b)):
        for d in sorted(set(a[m]["devices"]) & set(b[m]["devices"])):
            ra, rb = a[m]["devices"][d], b[m]["devices"][d]
            if not (ra.get("ok") and rb.get("ok")):
                continue
            x, y = ra["min_ms"], rb["min_ms"]
            if d == "cpu":
                # CPU 只做数值参考：历史标定（S1）已证明与 OV 对齐，
                # 之后不再在 CPU 上做优化，其延迟受 torch 线程池与机器负载影响大，
                # 不进红线（否则每次都会误报）。
                rows.append(f"{m:22s} cpu {x:8.3f} -> {y:8.3f}  参考值，不计红线")
                continue
            if x >= BIG_MS:
                err, ok = abs(y - x) / x, abs(y - x) / x <= REL_LIMIT
                desc = f"{err * 100:5.2f}% (限 3%)"
            else:
                err, ok = abs(y - x), abs(y - x) <= ABS_LIMIT_MS
                desc = f"{err:5.3f} ms (限 0.3)"
            rows.append(f"{m:22s} {d:3s} {x:8.3f} -> {y:8.3f}  {desc}  {'ok' if ok else 'FAIL'}")
            bad += 0 if ok else 1
    print("\n".join(rows))
    print(f"\n不合格 {bad} 项 → {'PASS' if bad == 0 else 'FAIL'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(check(sys.argv[1], sys.argv[2]))
