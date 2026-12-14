"""P4-4 端到端演示：给模型 + 输入 → 自动选端/切分，输出一份可读报告。

用法：
  python bench/p4_demo.py --model models/resnet18.onnx
  python bench/p4_demo.py --model bench/artifacts/p2/llama_tiny.safetensors --seq 40
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf  # noqa: E402
from bench.harness import compare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "resnet18.onnx"))
    ap.add_argument("--seq", type=int, default=0, help="变长输入的序列长度（llama/bert）")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    t0 = time.perf_counter()
    kw = {}
    if args.seq:
        kw["buckets"] = [16, 32, 64, 128]
    m = nf.load(args.model, **kw)
    t_load = (time.perf_counter() - t0) * 1000

    # 构造输入：ONNX 读图里的静态 shape；权重容器按 arch 生成
    if m.arch == "onnx":
        from npuforge.frontend.onnx_frontend import OnnxFrontend

        g = OnnxFrontend().load(args.model)
        feeds = {g.inputs[0].name: np.random.randn(*g.inputs[0].shape).astype(np.float32)}
    else:
        seq = args.seq or 16
        feeds = {"hidden": np.random.randn(1, seq, 32).astype(np.float32)}

    out = m.run(feeds)
    key = list(out)[0]
    y = np.asarray(out[key])
    r = compare({"run": lambda: m.run(feeds)}, reps=args.reps, warmup=1)
    d = r["results"]["run"]

    cg = m._compiled[list(m._compiled.keys())[0]]
    seg = getattr(cg, "segment_summary", None)
    seg = seg() if callable(seg) else seg
    stats = m.summary()
    rep = {
        "model": os.path.basename(args.model), "arch": m.arch,
        "device": m.device or "auto", "load_ms": round(t_load, 1),
        "latency_ms": {"min": d["min_ms"], "median": d["median_ms"]},
        "load": r["loadavg"], "bimodal": d["bimodal"],
        "output": {"name": key, "shape": list(y.shape)},
        "segments": seg, "buckets": m.buckets, "stats": stats,
    }
    m.close()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    json.dump(rep, open(os.path.join(ROOT, "bench", "p4_demo.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
