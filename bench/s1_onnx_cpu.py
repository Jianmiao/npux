"""S1-3：ONNX -> IR -> CPU 后端 端到端对拍。

对拍对象固定为 OpenVINO CPU，因为它是同机最可信的参考实现。
判定口径：
  cosine >= 0.999999 且 max_abs_err <= 1e-3  -> PASS
  另外记录 top1 是否一致（分类模型才比较）

产出：bench/s1_<model>.json
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np


def _median_ms(fn, warm=2, n=5):
    """预热 warm 次，再跑 n 次取中位数。冷启动数据不能用来对比性能。"""
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return out, round(float(np.median(ts)), 2)


def run_npuforge_cpu(graph, feeds):
    from npuforge.backends.cpu import CpuBackend

    t0 = time.perf_counter()
    compiled = CpuBackend().compile(graph, {})
    t_compile = (time.perf_counter() - t0) * 1000

    out, t_run = _median_ms(lambda: compiled.run(feeds))
    return out, {"compile_ms": round(t_compile, 2), "run_ms": t_run}


def run_openvino(path, feeds_arr):
    import openvino as ov

    core = ov.Core()
    model = core.read_model(path)
    compiled = core.compile_model(model, "CPU")
    res, ov_ms = _median_ms(lambda: compiled(feeds_arr))
    return {i.get_any_name(): np.asarray(res[i]) for i in compiled.outputs}, ov_ms


def compare(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    diff = np.abs(a - b)
    denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-12
    cos = float(a @ b / denom)
    return {
        "cosine": round(cos, 8),
        "max_abs_err": float(diff.max()),
        "mean_abs_err": float(diff.mean()),
        "p99_abs_err": float(np.percentile(diff, 99)),
        "ref_absmax": float(np.abs(a).max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--onnx", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # 导出时的文件名与模型短名不一定相同
    fname_map = {
        "bert-base": "bert-base.onnx",
        "whisper-tiny": "whisper-tiny-encoder.onnx",
        "qwen2.5-0.5b": "qwen2.5-0.5b-prefill.onnx",
    }
    onnx_path = args.onnx or os.path.join(
        ROOT, "models", fname_map.get(args.model, f"{args.model}.onnx"))
    out_path = args.out or os.path.join(ROOT, "bench", f"s1_{args.model}.json")
    if not os.path.exists(onnx_path):
        print(f"缺少 {onnx_path}，先跑 bench/s0_baseline_ov.py --models {args.model}")
        return 2

    print(f"=== {args.model} ===")
    print(f"onnx: {onnx_path}  ({os.path.getsize(onnx_path)/1e6:.1f} MB)")

    from npuforge.frontend import OnnxFrontend, summarize

    t0 = time.perf_counter()
    graph = OnnxFrontend().load(onnx_path)
    load_ms = (time.perf_counter() - t0) * 1000
    info = summarize(graph)
    print(f"前端: {load_ms:.1f} ms  节点 {info['nodes']}  算子种类 {info['types']}"
          f"  权重 {info['weights_mb']:.1f} MB")

    print("算子分布:")
    for k, v in info["by_type"].items():
        print(f"    {k:24s} {v}")

    # 覆盖率：用引擎的三后端并集口径
    from npuforge.engine import Engine

    eng = Engine()
    cov = eng.coverage(graph)
    print(f"\n覆盖率: union {cov['union_ratio']*100:.1f}%  "
          f"({cov['union_ops']}/{cov['total_ops']} 节点)  |  "
          f"可执行 {cov['executable_ratio']*100:.1f}%  "
          f"({cov['executable_ops']}/{cov['total_ops']} 节点, "
          f"{cov['executable_backends']})")
    for name, d in cov["per_backend"].items():
        print(f"    {name:5s} available={d['available']}  can_execute={d['can_execute']}  "
              f"ratio={d['ratio']*100:.1f}%")
    if cov["unsupported"]:
        print(f"    未覆盖: {cov['unsupported']}")

    # 造输入
    rng = np.random.default_rng(20261212)
    feeds = {}
    for t in graph.inputs:
        feeds[t.name] = rng.standard_normal(t.shape).astype(np.float32) \
            if "float" in t.dtype else np.ones(t.shape, dtype=np.int64)
    print(f"\n输入: " + ", ".join(f"{k}{v.shape}{v.dtype}" for k, v in feeds.items()))

    # 我们这边
    try:
        ours, t_ours = run_npuforge_cpu(graph, feeds)
        print(f"我们的 CPU 后端: 编译 {t_ours['compile_ms']} ms  执行 {t_ours['run_ms']} ms")
    except Exception as e:
        print(f"我们的 CPU 后端失败: {e!r}")
        import traceback
        traceback.print_exc()
        return 1

    # OpenVINO 参考
    ov_feeds = {list(feeds)[0]: feeds[list(feeds)[0]]}
    ref, ov_ms = run_openvino(onnx_path, ov_feeds)
    print(f"OpenVINO CPU: {ov_ms} ms")

    out_name = graph.outputs[0].name
    ref_arr = ref.get(out_name)
    if ref_arr is None:
        ref_arr = list(ref.values())[0]
    ours_arr = ours[out_name]

    if ours_arr.shape != ref_arr.shape:
        print(f"输出 shape 不一致: ours {ours_arr.shape} vs ref {ref_arr.shape}")
        return 1

    m = compare(ours_arr, ref_arr)
    top1_ours = int(np.argmax(ours_arr.ravel()[:1000]))
    top1_ref = int(np.argmax(ref_arr.ravel()[:1000]))

    passed = m["cosine"] >= 0.999999 and m["max_abs_err"] <= 1e-3
    print(f"\n对拍: cosine={m['cosine']:.8f}  max_abs={m['max_abs_err']:.3e}  "
          f"mean_abs={m['mean_abs_err']:.3e}  p99={m['p99_abs_err']:.3e}")
    print(f"top1: ours={top1_ours} ref={top1_ref} 一致={top1_ours == top1_ref}")
    print(f"判定: {'PASS' if passed else 'FAIL'}")

    report = {
        "model": args.model,
        "onnx": os.path.basename(onnx_path),
        "onnx_mb": round(os.path.getsize(onnx_path) / 1e6, 1),
        "frontend": {"load_ms": round(load_ms, 1), **info},
        "coverage": cov,
        "npuforge_cpu": t_ours,
        "openvino_cpu_ms": ov_ms,
        "accuracy": m,
        "top1": {"ours": top1_ours, "ref": top1_ref, "match": top1_ours == top1_ref},
        "passed": passed,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"-> {out_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
