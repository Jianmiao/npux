"""Z2-1 零编译运行时实机验收：任意宽度 LayerNorm/Softmax 与逐元素/归约组合。

只加载 artifacts/zero_kernels 的预编译内核 blob，运行期不 import npux.vcl。
跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_zero_runtime_bench.py --json docs\\z2_zero_runtime_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from npux.ir import GraphBuilder  # noqa: E402
from npux.zero_runtime import ZeroCompileRuntime  # noqa: E402

KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _softmax(x, axis=-1):
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _layernorm(x, scale, bias, eps):
    x = np.asarray(x, dtype=np.float64)
    w = x.shape[-1]
    rows = x.reshape(-1, w)
    mu = rows.mean(axis=1, keepdims=True)
    var = ((rows - mu) ** 2).mean(axis=1, keepdims=True)
    out = (rows - mu) / np.sqrt(var + eps) * scale.reshape(1, w) + bias.reshape(1, w)
    return out.reshape(x.shape)


def build_topo_c(seed=2026):
    """未见拓扑 C：(2,40) → 130(SiLU) → LN(width=130,eps=1e-3) → Softmax →
    96(Gemm+bias) → Softmax；全部宽度都不是 64 的整数倍（130/96/40）。"""
    rng = np.random.default_rng(seed)
    x = _f32(rng.standard_normal((2, 40)) * 2.0 - 0.5)
    w = {
        "w1": _f32(rng.standard_normal((40, 130)) * 0.12),
        "b1": _f32(rng.standard_normal(130) * 0.08),
        "ln_s": _f32(rng.uniform(0.8, 1.2, 130)),
        "ln_b": _f32(rng.standard_normal(130) * 0.03),
        "w2": _f32(rng.standard_normal((130, 96)) * 0.12),
        "b2": _f32(rng.standard_normal(96) * 0.08),
    }
    gb = GraphBuilder("z2_topo_c")
    gb.add_input("x", (2, 40), "float32")
    gb.set_shape("h1", (2, 130)); gb.add_op("MatMul", ["x", "w1"], ["h1"])
    gb.set_shape("a1", (2, 130)); gb.add_op("Add", ["h1", "b1"], ["a1"])
    gb.set_shape("s1", (2, 130)); gb.add_op("Silu", ["a1"], ["s1"])
    gb.set_shape("ln", (2, 130))
    gb.add_op("LayerNormalization", ["s1", "ln_s", "ln_b"], ["ln"], axis=1, epsilon=1e-3)
    gb.set_shape("p1", (2, 130)); gb.add_op("Softmax", ["ln"], ["p1"], axis=1)
    gb.set_shape("h2", (2, 96)); gb.add_op("MatMul", ["p1", "w2"], ["h2"])
    gb.set_shape("a2", (2, 96)); gb.add_op("Add", ["h2", "b2"], ["a2"])
    gb.set_shape("y", (2, 96)); gb.add_op("Softmax", ["a2"], ["y"], axis=-1)
    gb.add_output("y", (2, 96), "float32")
    g = gb.build()
    g.weights.update(w)
    return g, x, w


def ref_topo_c(x, w):
    h1 = x @ w["w1"] + w["b1"]
    s1 = h1 / (1.0 + np.exp(-h1))
    ln = _layernorm(s1, w["ln_s"], w["ln_b"], 1e-3)
    p1 = _softmax(ln, axis=1)
    a2 = p1 @ w["w2"] + w["b2"]
    return _softmax(a2, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    rep = {"stage": "Z2-1", "title": "任意宽度 LayerNorm/Softmax 零编译组合实机验收",
           "kernel_dir": KDIR}
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        gc, xc, wc = build_topo_c()
        t0 = time.perf_counter()
        yc = rt.execute(gc, {"x": xc})["y"]
        first_c = time.perf_counter() - t0
        rc = ref_topo_c(xc, wc)
        s_first = rt.stats()

        t0 = time.perf_counter()
        yc2 = rt.execute(gc, {"x": xc})["y"]
        second_c = time.perf_counter() - t0

        # 同拓扑换任意权重（含任意 eps 的 LN 路径 / 非 64 宽 Softmax）
        gc2, xc2, wc2 = build_topo_c(seed=9981)
        t0 = time.perf_counter()
        yc_w = rt.execute(gc2, {"x": xc2})["y"]
        swap_s = time.perf_counter() - t0
        rc_w = ref_topo_c(xc2, wc2)
        s_final = rt.stats()

        rep.update({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "vcl_loaded": "npux.vcl" in sys.modules,
            "compiler_backend_loaded": "npux.backends.npu" in sys.modules,
            "compile_calls": s_final["compile_calls"],
            "topo_c": {
                "desc": "(2,40)→130(SiLU)→LN(130,eps=1e-3)→Softmax(axis=1)→96(Gemm+bias)→Softmax",
                "first_run_s": round(first_c, 4),
                "second_run_s": round(second_c, 4),
                "repeat_maxabs": float(np.abs(yc - yc2).max()),
                "graphs_loaded_after_first": s_first["graphs_loaded"],
                "kernel_calls_after_first": s_first["kernel_calls"],
                "load_seconds_after_first": s_first["load_seconds"],
                "cos": _cos(yc, rc),
                "maxabs": float(np.abs(yc - rc).max()),
                "prob_sum_rows1": float(yc.sum(axis=1).max()),
                "prob_sum_rows1_min": float(yc.sum(axis=1).min()),
                "prob_sum_rows2": float(yc.sum(axis=-1).max()),
                "prob_sum_rows2_min": float(yc.sum(axis=-1).min()),
                "weight_swap_s": round(swap_s, 4),
                "weight_swap_cos": _cos(yc_w, rc_w),
                "weight_swap_maxabs": float(np.abs(yc_w - rc_w).max()),
                "weight_swap_graphs_loaded": s_final["graphs_loaded"],
            },
            "totals": s_final,
        })
    finally:
        rt.close()

    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(rep, fp, ensure_ascii=False, indent=2)
        print(f"-> {args.json}")


if __name__ == "__main__":
    main()