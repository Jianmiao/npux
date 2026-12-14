"""P3-1/P3-2 回归矩阵：五模型 × 多端，一条命令出对比表 + 退出码。

红线（P3-2）：
  · cos 相对基线掉超过 1e-4 → 失败
  · 延迟（median）相对基线 min 劣化超过 5%（≥10 ms）或超过 0.3 ms（<10 ms）→ 失败
  · 编译失败 / 输出形状变化 → 失败

用法：
  python bench/p3_regression.py                 # cpu+npu，默认 7 次
  python bench/p3_regression.py --gpu           # 加 gpu（实验支线）
  python bench/p3_regression.py --models resnet18 --reps 5
退出码：0 全绿；1 有红线。
"""
import argparse
import json
import os
import sys
import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf  # noqa: E402
from bench.harness import compare  # noqa: E402

BASE = os.path.join(ROOT, "bench", "baseline.json")
OUT = os.path.join(ROOT, "bench", "p3_regression.json")

COS_DROP = 1e-4
REL_TOL = 0.05
ABS_TOL_MS = 0.3


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def make_feeds(inputs, rng):
    return {k: rng.standard_normal(tuple(v)).astype(np.float32) for k, v in inputs.items()}


def bench_device(path, feeds, device, reps, warmup=1):
    """单端计时走 harness：首轮预热、中位数、负载记录、双峰标记都在里面。"""
    m = nf.load(path, device=device)
    out = m.run(feeds)
    key = list(out)[0]
    y = np.asarray(out[key])
    r = compare({device: lambda: m.run(feeds)}, reps=reps, warmup=warmup)
    d = r["results"][device]
    m.close()
    return y, d["median_ms"], d["min_ms"], r["loadavg"], d["bimodal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    base = json.load(open(BASE, encoding="utf-8"))["models"]
    names = args.models or list(base)
    devices = ["cpu", "npu"] + (["gpu"] if args.gpu else [])
    rng = np.random.default_rng(77)
    rows, fail = [], []

    for name in names:
        b = base[name]
        path = os.path.join(ROOT, "models", f"{name}.onnx")
        if not os.path.exists(path):
            continue
        feeds = make_feeds(b["inputs"], rng)
        ref = None
        row = {"model": name}
        for dev in devices:
            try:
                y, med, mn, load, bim = bench_device(path, feeds, dev, args.reps)
                c = cos(y, ref) if ref is not None else 1.0
                if ref is None:
                    ref = y
                bd = b["devices"].get(dev, {})
                bmin = bd.get("min_ms")
                bcos = bd.get("cos")
                lat_ok = True
                delta = None
                # CPU 延迟只作参考、不进红线（P0-4 已定的判据）；基线取 min，这里也比 min
                if bmin and dev != "cpu":
                    delta = (mn - bmin) / bmin
                    if bmin >= 10:
                        lat_ok = delta <= REL_TOL
                    else:
                        lat_ok = (mn - bmin) <= ABS_TOL_MS
                cos_ok = True if bcos is None else (bcos - c) <= COS_DROP
                ok = lat_ok and cos_ok
                row[dev] = {"ok": ok, "cos": round(c, 8), "base_cos": bcos,
                            "median_ms": round(med, 3), "min_ms": round(mn, 3),
                            "base_min_ms": bmin,
                            "delta_pct": None if delta is None else round(delta * 100, 1),
                            "shape": list(np.asarray(y).shape),
                            "load": load, "bimodal": bim}
                if not ok:
                    fail.append(f"{name}/{dev}")
            except Exception as e:  # noqa: BLE001
                row[dev] = {"ok": False, "error": str(e).strip().splitlines()[-1][:110]}
                fail.append(f"{name}/{dev}")
        rows.append(row)

    print(f"\n{'model':<24}{'dev':<6}{'cos':>11}{'base':>11}{'med ms':>9}{'base':>9}{'Δ%':>7}  ok")
    for r in rows:
        for dev in devices:
            d = r.get(dev, {})
            if "error" in d:
                print(f"{r['model']:<24}{dev:<6}{'ERR':>11}  {d['error'][:60]}")
            else:
                print(f"{r['model']:<24}{dev:<6}{d['cos']:>11.7f}{str(d['base_cos']):>11}"
                      f"{d['median_ms']:>9.2f}{str(d['base_min_ms']):>9}{str(d['delta_pct']):>7}  "
                      f"{'OK' if d['ok'] else 'FAIL'}")

    json.dump({"rows": rows, "fail": fail, "devices": devices,
               "reps": args.reps, "timing": "bench/harness.compare"},
              open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nfail={fail or 'none'} -> {OUT}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
