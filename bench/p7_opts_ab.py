"""P7：编译选项 A/B（同轮交错，避免冷热漂移）。

对比 baseline 与 PERFORMANCE_HINT=LATENCY 等组合，输出每项相对 baseline 的比值。
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import npuforge as nf  # noqa: E402
from bench.harness import compare  # noqa: E402

MODELS = {
    "resnet18": ("models/resnet18.onnx", "input", [1, 3, 224, 224]),
    "mobilenetv2": ("models/mobilenetv2.onnx", "input", [1, 3, 224, 224]),
    "bert-base": ("models/bert-base.onnx", "hidden", [1, 128, 768]),
    "whisper-tiny-encoder": ("models/whisper-tiny-encoder.onnx", "hidden", [1, 1500, 384]),
    "qwen2.5-0.5b-prefill": ("models/qwen2.5-0.5b-prefill.onnx", "hidden", [1, 128, 896]),
}

VARIANTS = {
    "base": "",
    "latency": "PERFORMANCE_HINT=LATENCY",
    "exec_perf": "EXECUTION_MODE_HINT=PERFORMANCE",
    "lat_tiles": "PERFORMANCE_HINT=LATENCY NPU_TILES=2",
    "lat_maxtiles": "PERFORMANCE_HINT=LATENCY NPU_MAX_TILES=2",
    "dynquant": "NPU_COMPILER_DYNAMIC_QUANTIZATION=YES",
    "qdq_aggr": "NPU_QDQ_OPTIMIZATION_AGGRESSIVE=YES",
    "prec_f16": "INFERENCE_PRECISION_HINT=f16",
}

# 需要独立设置环境变量（不是编译选项）的实验
TILE_VARIANTS = {"tiles1": "1", "tiles1_lat": "1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--reps", type=int, default=40)
    args = ap.parse_args()

    path, iname, shp = MODELS[args.model]
    x = np.random.default_rng(11).standard_normal(shp).astype(np.float32)
    models, report = {}, {"model": args.model, "shape": shp, "variants": {}}
    base_out = None
    for name, opts in VARIANTS.items():
        os.environ["NPUFORGE_EXTRA_OPTIONS"] = opts
        try:
            m = nf.load(os.path.join(ROOT, path), device="npu")
        except Exception as e:  # noqa: BLE001
            report["variants"][name] = {"opts": opts, "ok": False, "error": repr(e)[:300]}
            print(f"{name:12s} FAIL {e!r}"[:200])
            continue
        out = np.asarray(next(iter(m.run({iname: x}).values())), np.float64).ravel()
        if base_out is None:
            base_out = out
            cos = 1.0
        else:
            cos = float(np.dot(out, base_out) / (np.linalg.norm(out) * np.linalg.norm(base_out) + 1e-12))
        models[name] = m
        report["variants"][name] = {"opts": opts, "ok": True, "cos_vs_base": round(cos, 6)}
        print(f"{name:12s} compiled, cos {cos:.6f}", flush=True)

    if "base" not in models:
        print("baseline 未编译成功，退出")
        return 1

    # 第二组：tile 数由 Compiler 构造参数决定，必须单独设环境变量
    for name, tiles in TILE_VARIANTS.items():
        os.environ["NPUFORGE_TILES"] = tiles
        os.environ["NPUFORGE_EXTRA_OPTIONS"] = \
            "PERFORMANCE_HINT=LATENCY" if name.endswith("lat") else ""
        try:
            m = nf.load(os.path.join(ROOT, path), device="npu")
        except Exception as e:  # noqa: BLE001
            report["variants"][name] = {"tiles": tiles, "ok": False, "error": repr(e)[:300]}
            print(f"{name:12s} FAIL {e!r}"[:200])
            continue
        out = np.asarray(next(iter(m.run({iname: x}).values())), np.float64).ravel()
        cos = float(np.dot(out, base_out) / (np.linalg.norm(out) * np.linalg.norm(base_out) + 1e-12))
        models[name] = m
        report["variants"][name] = {"tiles": tiles, "ok": True, "cos_vs_base": round(cos, 6)}
        print(f"{name:12s} compiled tiles={tiles}, cos {cos:.6f}", flush=True)
    os.environ.pop("NPUFORGE_TILES", None)
    os.environ["NPUFORGE_EXTRA_OPTIONS"] = ""

    fns = {n: (lambda m=models[n], n=n: m.run({iname: x})) for n in models}
    r = compare(fns, reps=args.reps, warmup=2, shuffle=True)
    base = r["results"]["base"]["median_ms"]
    for n, v in r["results"].items():
        rel = round(base / v["median_ms"], 4)
        report["variants"][n].update(v)
        report["variants"][n]["speedup_vs_base"] = rel
        print(f"{n:12s} med {v['median_ms']:9.3f}  min {v['min_ms']:9.3f}  "
              f"vs_base {rel:.3f}  bimodal {v['bimodal']}")
    report["load"] = r["loadavg"]

    out = os.path.join(ROOT, "bench", f"p7_opts_ab_{args.model}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
