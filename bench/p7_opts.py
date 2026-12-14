"""P7：VCL 编译选项扫描（NPU_TURBO / TILES / PERFORMANCE_HINT 等）。

用法：
    python bench/p7_opts.py --model resnet18
每个选项独立起一个进程调用更干净，但这里用同一进程逐项改环境变量后重建
NpuBackend，避免反复启动解释器。
"""
import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import npuforge as nf  # noqa: E402

MODELS = {
    "resnet18": ("models/resnet18.onnx", "input", [1, 3, 224, 224]),
    "mobilenetv2": ("models/mobilenetv2.onnx", "input", [1, 3, 224, 224]),
    "bert-base": ("models/bert-base.onnx", "hidden", [1, 128, 768]),
}

VARIANTS = [
    ("baseline", ""),
    ("turbo_yes", "NPU_TURBO=YES"),
    ("turbo_1", "NPU_TURBO=1"),
    ("tiles2", "NPU_TILES=2"),
    ("maxtiles2", "NPU_MAX_TILES=2"),
    ("hint_latency", "PERFORMANCE_HINT=LATENCY"),
    ("execmode", "EXECUTION_MODE_HINT=PERFORMANCE"),
]


def bench(m, iname, x, n=25):
    for _ in range(3):
        m.run({iname: x})
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        m.run({iname: x})
        ts.append((time.perf_counter() - t) * 1e3)
    return round(statistics.median(ts), 3), round(min(ts), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    path, iname, shp = MODELS[args.model]
    x = np.random.default_rng(7).standard_normal(shp).astype(np.float32)
    report = {}
    for name, opts in VARIANTS:
        os.environ["NPUFORGE_EXTRA_OPTIONS"] = opts
        t0 = time.perf_counter()
        try:
            m = nf.load(os.path.join(ROOT, path), device="npu")
            med, mn = bench(m, iname, x)
            report[name] = {"opts": opts, "median_ms": med, "min_ms": mn,
                            "compile_ms": round((time.perf_counter() - t0) * 1e3, 1),
                            "ok": True}
            print(f"{name:14s} {opts:32s} median {med:8.3f}  min {mn:8.3f}", flush=True)
            m.close()
        except Exception as e:  # noqa: BLE001
            report[name] = {"opts": opts, "ok": False, "error": repr(e)[:300]}
            print(f"{name:14s} {opts:32s} FAIL {e!r}"[:220], flush=True)

    out = args.out or os.path.join(ROOT, "bench", f"p7_opts_{args.model}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
