"""S1 压实：CPU 后端到底慢在哪。

不猜，逐节点计时。输出：
  - 按算子类型聚合的累计耗时与占比
  - 单节点最贵的 top 12
  - numpy 的 BLAS 配置（线程数很可能是主因）
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

FNAME = {
    "bert-base": "bert-base.onnx",
    "whisper-tiny": "whisper-tiny-encoder.onnx",
    "qwen2.5-0.5b": "qwen2.5-0.5b-prefill.onnx",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from npuforge.backends.cpu.executor import OPS
    from npuforge.frontend import OnnxFrontend

    path = os.path.join(ROOT, "models", FNAME.get(args.model, f"{args.model}.onnx"))
    graph = OnnxFrontend().load(path)

    # BLAS 信息：numpy 的 matmul 走哪个后端、几个线程
    blas = {}
    try:
        import threadpoolctl

        for info in threadpoolctl.threadpool_info():
            blas[info.get("internal_api", info.get("user_api", "?"))] = info.get("num_threads")
    except Exception:
        blas = {"note": "threadpoolctl 未安装"}

    rng = np.random.default_rng(20261212)
    feeds = {t.name: rng.standard_normal(t.shape).astype(np.float32) for t in graph.inputs}

    # 在完整前向里逐节点计时：下游节点的输入必须由上游产出，不能单独喂
    def instrumented_run(graph, feeds):
        vals = {k: np.asarray(v) for k, v in graph.weights.items()}
        vals.update(feeds)
        stats = []
        for node in graph.topo():
            fn = OPS.get(node.type)
            if fn is None:
                raise NotImplementedError(node.type)
            t0 = time.perf_counter()
            out = fn(node, vals)
            dt = (time.perf_counter() - t0) * 1000
            vals.update(out)
            stats.append({"op": node.type, "name": node.name, "ms": dt})
        return stats, vals

    warm, _ = instrumented_run(graph, feeds)  # 预热，排除首次分配
    # 多轮取每节点中位数：单轮受负载波动影响太大，结论会飘
    rounds = []
    for _ in range(max(1, args.repeat)):
        st, _ = instrumented_run(graph, feeds)
        rounds.append(st)
    per_node = []
    for i, base in enumerate(rounds[0]):
        ms = float(np.median([r[i]["ms"] for r in rounds]))
        per_node.append({"op": base["op"], "name": base["name"], "ms": ms})

    type_acc = {}
    for s in per_node:
        a = type_acc.setdefault(s["op"], {"ms": 0.0, "n": 0})
        a["ms"] += s["ms"]
        a["n"] += 1

    total = sum(v["ms"] for v in type_acc.values())
    report = {
        "model": args.model,
        "nodes": len(per_node),
        "blas": blas,
        "numpy": np.__version__,
        "total_node_ms": round(total, 2),
        "by_type": {
            k: {"ms": round(v["ms"], 2), "n": v["n"],
                "pct": round(v["ms"] / total * 100, 1) if total else 0}
            for k, v in sorted(type_acc.items(), key=lambda kv: -kv[1]["ms"])
        },
        "top_nodes": sorted(per_node, key=lambda x: -x["ms"])[:12] if per_node else [],
    }

    print(f"=== {args.model} ===")
    print(f"numpy {np.__version__}  BLAS {blas}")
    print(f"逐节点累计 {total:.1f} ms / {len(per_node)} 节点")
    print(f"\n{'op':22s} {'n':>5s} {'ms':>9s} {'pct':>6s}")
    print("-" * 48)
    for k, v in list(report["by_type"].items())[:14]:
        print(f"{k:22s} {v['n']:5d} {v['ms']:9.2f} {v['pct']:5.1f}%")
    if report["top_nodes"]:
        print(f"\n最贵的单节点:")
        for n in report["top_nodes"][:8]:
            print(f"  {n['op']:18s} {n['ms']:8.3f} ms  {n['name'][:48]}")

    out = args.out or os.path.join(ROOT, "bench", f"s1_profile_{args.model}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
