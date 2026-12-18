"""通用动态 ONNX 后端验收：静态 ONNX（先导出动态 manifest）→ CPU 参考对拍。

用法：
  python bench/bench_dynamic_onnx.py models/mobilenetv2.onnx --work-dir artifacts/dynamic/mobilenetv2
  python bench/bench_dynamic_onnx.py models/bert-base.onnx --work-dir artifacts/dynamic/bert --rebuild
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npux.dynamic import DynamicModelRuntime, build_dynamic_onnx  # noqa: E402
from npux import loader as nf  # noqa: E402


def make_feeds(manifest):
    rng = np.random.default_rng(20261218)
    feeds = {}
    for m in manifest["segments"][0]["inputs"]:
        shape = tuple(int(x) for x in m["shape"])
        dt = m.get("dtype", "float32")
        if dt in ("float32", "float64"):
            # 混合正负、量级适中，避免全零激活让误差看不出差异。
            x = rng.standard_normal(shape, dtype=np.float32) * 0.5
        elif dt == "float16":
            x = (rng.standard_normal(shape) * 0.5).astype(np.float16)
        elif dt in ("int64", "int32"):
            span = 32 if len(shape) >= 2 else 16
            x = rng.integers(0, span, size=shape, dtype=np.int64)
            if dt == "int32":
                x = x.astype(np.int32)
        elif dt == "bool":
            x = rng.integers(0, 2, size=shape).astype(bool)
        else:
            x = rng.standard_normal(shape).astype(np.float32)
        feeds[m["name"]] = x
    return feeds


def metrics(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    diff = af - bf
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    mean_abs = float(np.mean(np.abs(diff))) if diff.size else 0.0
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / denom) if denom > 0 else 1.0
    rl2 = float(np.linalg.norm(diff) / (np.linalg.norm(af) + 1e-12))
    return {
        "cos": round(cos, 7),
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rel_l2": rl2,
        "nan_or_inf": int((~np.isfinite(a)).sum() + (~np.isfinite(b)).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--no-cpu", action="store_true", help="只跑动态后端（不做 CPU 参考对拍）")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--lazy", action="store_true", help="把 segment 设为 lazy 测试反复装载")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    onnx_path = os.path.abspath(args.onnx)
    work_dir = os.path.abspath(args.work_dir)
    manifest_path = os.path.join(work_dir, "manifest.json")

    t0 = time.perf_counter()
    if args.rebuild or not os.path.exists(manifest_path):
        manifest = build_dynamic_onnx(onnx_path, work_dir)
    else:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    build_s = time.perf_counter() - t0

    feeds = make_feeds(manifest)
    seg = manifest["segments"][0]

    golden = None
    cpu_s = None
    if not args.no_cpu:
        t0 = time.perf_counter()
        m = nf.load(onnx_path, device="cpu")
        out_cpu = m.run(feeds)
        cpu_s = time.perf_counter() - t0
        golden = {k: np.asarray(v) for k, v in out_cpu.items()}

    logs = []
    rt = DynamicModelRuntime(
        manifest_path,
        log=lambda s: (logs.append(s), print(s))[1],
        lazy_segments=[seg["name"]] if args.lazy else None,
    )
    try:
        # 首次调用（含图初始化/队列建立）；lazy 模式下每次调用都重新装载。
        t0 = time.perf_counter()
        out = rt.run(**feeds)
        first_s = time.perf_counter() - t0
        if len(seg["outputs"]) == 1:
            out = {seg["outputs"][0]["name"]: out}
        last_out = out
        times = []
        for _ in range(max(0, args.runs)):
            t0 = time.perf_counter()
            last_out = rt.run(**feeds)
            times.append(time.perf_counter() - t0)
        if isinstance(last_out, dict):
            out = last_out
        else:
            out = {seg["outputs"][0]["name"]: last_out}
        stats = rt.stats()
        pool_bytes = rt.pool_bytes
    finally:
        rt.close()

    result = {
        "model": manifest["name"],
        "onnx": onnx_path,
        "work_dir": work_dir,
        "build_or_load_s": round(build_s, 3),
        "blob_bytes": seg["blob_bytes"],
        "pool_bytes": pool_bytes,
        "num_weights": len(seg["weights"]),
        "first_run_s": round(first_s, 4),
        "steady_run_s": [round(x, 4) for x in times],
        "steady_mean_s": round(float(np.mean(times)), 4) if times else None,
        "cpu_reference_s": round(cpu_s, 4) if cpu_s is not None else None,
        "stats": stats,
        "outputs": {},
    }

    ok = True
    for meta in seg["outputs"]:
        nm = meta["name"]
        y = out[nm]
        entry = {"shape": list(y.shape), "dtype": str(y.dtype)}
        if golden is not None:
            if nm in golden:
                g = golden[nm]
            elif len(golden) == 1:
                g = next(iter(golden.values()))
            else:
                g = None
            if g is None:
                entry["error"] = f"CPU 输出里没有 {nm}（共有 {list(golden)}）"
                ok = False
            else:
                entry["vs_cpu"] = metrics(y, g)
                if entry["vs_cpu"].get("shape_mismatch"):
                    ok = False
                elif entry["vs_cpu"]["nan_or_inf"]:
                    ok = False
        result["outputs"][nm] = entry

    print("\n=== 动态通用后端验收 ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()