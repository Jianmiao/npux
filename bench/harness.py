"""统一基准 harness（P0-3）。

纪律落进工具，而不是只写在文档里：

  1. **同轮交错**：每一轮把所有候选各跑一次，消除机器负载漂移
  2. **中位数**：不用均值，避免被偶发卡顿拉偏
  3. **剔除首轮**：首轮含预热（编译/页错误/缓存填充）
  4. **记录负载**：loadavg 或进程数，输出里带上，便于判断数据可信度
  5. **双峰检测**：同一候选的样本若分成两簇（比值 >1.8），直接标出，不静默取中位数

用法：
    from bench.harness import compare
    r = compare({"A": fn_a, "B": fn_b}, reps=15)
    print(r)
"""
from __future__ import annotations

import statistics
import time


def _loadavg():
    try:
        import os
        return round(os.getloadavg()[0], 2)
    except (ImportError, AttributeError, OSError):
        pass
    try:  # Windows 没有 getloadavg，用进程数近似
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-Process).Count"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip())
    except Exception:  # noqa: BLE001
        return None


def _bimodal(xs: list[float], ratio: float = 1.8) -> bool:
    if len(xs) < 4:
        return False
    s = sorted(xs)
    mid = len(s) // 2
    lo, hi = statistics.median(s[:mid]), statistics.median(s[mid:])
    return lo > 0 and hi / lo > ratio


def compare(fns: dict, reps: int = 15, warmup: int = 1, shuffle: bool = False) -> dict:
    """同轮交错测多个实现，返回每个实现的中位数/极值/双峰标记。

    shuffle=True 时每轮打乱候选顺序：NPU 频率会随负载爬升，固定顺序会让
    第一个候选长期吃冷态、最后一个吃热态，逐项对比时这是系统性偏差。
    """
    for _ in range(warmup):
        for fn in fns.values():
            fn()

    samples = {k: [] for k in fns}
    order = list(fns)
    for _ in range(reps):
        if shuffle:
            import random
            random.shuffle(order)
        for k in order:
            t0 = time.perf_counter()
            fns[k]()
            samples[k].append(time.perf_counter() - t0)

    # 剔除首轮（预热残留）
    samples = {k: v[1:] if len(v) > 3 else v for k, v in samples.items()}
    out = {}
    for k, v in samples.items():
        med = statistics.median(v)
        out[k] = {"median_ms": round(med * 1e3, 4),
                  "min_ms": round(min(v) * 1e3, 4),
                  "max_ms": round(max(v) * 1e3, 4),
                  "n": len(v),
                  "bimodal": _bimodal(v)}
    base = min(out.values(), key=lambda d: d["median_ms"])["median_ms"]
    for d in out.values():
        d["ratio_vs_best"] = round(d["median_ms"] / base, 3)
    return {"results": out, "loadavg": _loadavg(), "reps": reps}


def _selftest():
    """已知快慢两个实现，验证 harness 能分出高下。"""
    def fast():
        sum(range(2000))

    def slow():
        sum(range(12000))

    r = compare({"fast": fast, "slow": slow}, reps=9)
    f, s = r["results"]["fast"], r["results"]["slow"]
    ok = s["median_ms"] > f["median_ms"] * 2
    print(f"fast {f['median_ms']} ms  slow {s['median_ms']} ms  "
          f"ratio {s['ratio_vs_best']}  loadavg={r['loadavg']}  判定 {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if _selftest() else 1)
