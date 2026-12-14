"""P7-1：NPUForge 与 OpenVINO NPU 的同轮对战基准。

验收口径：同一进程、同一轮内交错跑两家实现，取中位数与最小值。
ratio = OV / ours，>1 表示我们更快。

三个候选：
  ours_f32  —— 公开 API 原样：喂 float32，内部转 f16
  ours_f16  —— 喂 float16，跳过每轮类型转换（文档化的原生输入路径）
  ov_npu    —— OpenVINO 官方 NPU plugin，喂 float32（官方 API 原样）

用法：
    python bench/p7_duel.py --models resnet18,mobilenetv2
    python bench/p7_duel.py --reps 30
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, ".torch"))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf"))

import numpy as np  # noqa: E402

import npuforge as nf  # noqa: E402
from bench.harness import compare  # noqa: E402

MODELS = {
    "resnet18": ("models/resnet18.onnx", "input"),
    "mobilenetv2": ("models/mobilenetv2.onnx", "input"),
    "bert-base": ("models/bert-base.onnx", "hidden"),
    "whisper-tiny-encoder": ("models/whisper-tiny-encoder.onnx", "hidden"),
    "qwen2.5-0.5b-prefill": ("models/qwen2.5-0.5b-prefill.onnx", "hidden"),
}
OV_KEYS = {"resnet18": "resnet18", "mobilenetv2": "mobilenetv2",
           "bert-base": "bert-base", "whisper-tiny-encoder": "whisper-tiny",
           "qwen2.5-0.5b-prefill": "qwen2.5-0.5b"}

OUT = os.path.join(ROOT, "bench", "p7_duel.json")


def load_shapes(name):
    with open(os.path.join(ROOT, "bench", "baseline.json"), encoding="utf-8") as f:
        base = json.load(f)["models"]
    return base[name]["inputs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    import openvino as ov
    core = ov.Core()
    rng = np.random.default_rng(20261213)
    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "openvino": ov.__version__, "reps": args.reps, "models": {}}
    if os.path.exists(args.out):  # 分批跑时保留其它模型的历史结果
        try:
            with open(args.out, encoding="utf-8") as f:
                old = json.load(f)
            report["models"] = old.get("models", {})
        except Exception:  # noqa: BLE001
            pass

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        if name not in MODELS:
            print(f"跳过未知模型 {name}")
            continue
        path, iname = MODELS[name]
        path = os.path.join(ROOT, path)
        shapes = load_shapes(name)
        shp = list(shapes.values())[0]
        x32 = rng.standard_normal(shp).astype(np.float32)
        x16 = x32.astype(np.float16)
        print(f"\n=== {name} {shp} ===", flush=True)

        t0 = time.perf_counter()
        ours = nf.load(path, device="npu")
        t_nf = (time.perf_counter() - t0) * 1e3
        print(f"  npuforge compile {t_nf:.0f} ms", flush=True)

        t0 = time.perf_counter()
        ov_model = core.read_model(path)
        ov_npu = core.compile_model(ov_model, "NPU")
        t_ov = (time.perf_counter() - t0) * 1e3
        ov_in = ov_npu.input(0)
        print(f"  openvino compile {t_ov:.0f} ms", flush=True)

        fns = {
            "ours_f32": lambda: ours.run({iname: x32}),
            "ours_f32_nocopy": lambda: ours.run({iname: x32}, copy_output=False),
            "ours_f16": lambda: ours.run({iname: x16}),
            "ov_npu": lambda: ov_npu({ov_in: x32}),
        }

        # 先各跑一次核对输出量级，避免比的是空图
        a = np.asarray(next(iter(ours.run({iname: x32}).values())), dtype=np.float64).ravel()
        b = np.asarray(ov_npu({ov_in: x32})[ov_npu.output(0)], dtype=np.float64).ravel()
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        print(f"  cos(ours_f32, ov) = {cos:.6f}  dims {a.size}/{b.size}", flush=True)

        r = compare(fns, reps=args.reps, warmup=2, shuffle=True)
        res = r["results"]
        for k, v in res.items():
            ratio = round(res["ov_npu"]["median_ms"] / v["median_ms"], 4)
            v["speedup_vs_ov"] = ratio
        report["models"][name] = {"shape": shp, "cos_vs_ov": round(cos, 7),
                                  "compile_ms": {"npuforge": round(t_nf, 1),
                                                 "openvino": round(t_ov, 1)},
                                  "results": res, "load": r["loadavg"]}
        for k, v in res.items():
            print(f"  {k:9s} med {v['median_ms']:9.3f}  min {v['min_ms']:9.3f}  "
                  f"vs_ov {v['speedup_vs_ov']:.3f}  bimodal {v['bimodal']}", flush=True)
        ours.close()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n-> {args.out}")
    print(f"{'model':24s} {'standard':>10s} {'nocopy':>10s}")
    for name, e in report["models"].items():
        r = e["results"]
        print(f"{name:24s} {r['ours_f32']['speedup_vs_ov']:10.3f} "
              f"{r['ours_f32_nocopy']['speedup_vs_ov']:10.3f}")
    for mode in ("ours_f32", "ours_f32_nocopy"):
        rs = [e["results"][mode]["speedup_vs_ov"] for e in report["models"].values()
              if mode in e["results"]]
        if rs:
            print(f"{mode}: min {min(rs):.3f}  mean {sum(rs)/len(rs):.3f}  n={len(rs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
