"""Z1 零编译运行时实机验收：未见过的拓扑首次运行 0 编译。

只加载 artifacts/zero_kernels 的预编译内核 blob，运行期不 import npux.vcl。
跑法：
    .\\.venv\\Scripts\\python.exe bench\\z1_zero_runtime_bench.py
    .\\.venv\\Scripts\\python.exe bench\\z1_zero_runtime_bench.py --json docs\\z1_zero_runtime_bench.json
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


def build_topo_a(seed=123):
    """40→96→40(SiLU+残差)→32→64(ReLU)"""
    rng = np.random.default_rng(seed)
    x = _f32(rng.standard_normal((1, 40)))
    w = {
        "w1": _f32(rng.standard_normal((40, 96)) * 0.12), "b1": _f32(rng.standard_normal(96) * 0.05),
        "w2": _f32(rng.standard_normal((96, 40)) * 0.12), "b2": _f32(rng.standard_normal(40) * 0.05),
        "w3": _f32(rng.standard_normal((40, 32)) * 0.12), "b3": _f32(rng.standard_normal(32) * 0.05),
        "w4": _f32(rng.standard_normal((32, 64)) * 0.12), "b4": _f32(rng.standard_normal(64) * 0.05),
    }
    gb = GraphBuilder("z1_topo_a")
    gb.add_input("x", (1, 40), "float32")
    for i, (a, b, dim) in enumerate([("x", "w1", 96), ("s1", "w2", 40), ("r", "w3", 32), ("a3", "w4", 64)]):
        gb.set_shape(f"h{i+1}", (1, dim)); gb.add_op("MatMul", [a, b], [f"h{i+1}"])
        gb.set_shape(f"a{i+1}", (1, dim)); gb.add_op("Add", [f"h{i+1}", f"b{i+1}"], [f"a{i+1}"])
        if i == 0:
            gb.set_shape("s1", (1, dim)); gb.add_op("Silu", ["a1"], ["s1"])
        elif i == 1:
            gb.set_shape("r", (1, 40)); gb.add_op("Add", ["a2", "x"], ["r"])
    gb.set_shape("y", (1, 64)); gb.add_op("Relu", ["a4"], ["y"])
    gb.add_output("y", (1, 64), "float32")
    g = gb.build(); g.weights.update(w)
    return g, x, w


def ref_topo_a(x, w):
    h1 = x @ w["w1"] + w["b1"]
    s1 = h1 / (1 + np.exp(-h1))
    r = s1 @ w["w2"] + w["b2"] + x
    a3 = r @ w["w3"] + w["b3"]
    a4 = a3 @ w["w4"] + w["b4"]
    return np.maximum(a4, 0.0)


def build_topo_b(seed=777):
    """48→80→48(Sigmoid * x)→64→LayerNorm→Softmax"""
    rng = np.random.default_rng(seed)
    x = _f32(rng.standard_normal((1, 48)))
    w = {
        "w1": _f32(rng.standard_normal((48, 80)) * 0.10), "b1": _f32(rng.standard_normal(80) * 0.04),
        "w2": _f32(rng.standard_normal((80, 48)) * 0.10), "b2": _f32(rng.standard_normal(48) * 0.04),
        "w3": _f32(rng.standard_normal((48, 64)) * 0.10), "b3": _f32(rng.standard_normal(64) * 0.04),
        "ln_s": _f32(rng.uniform(0.8, 1.2, 64)), "ln_b": _f32(rng.standard_normal(64) * 0.02),
    }
    gb = GraphBuilder("z1_topo_b")
    gb.add_input("x", (1, 48), "float32")
    gb.set_shape("h1", (1, 80)); gb.add_op("MatMul", ["x", "w1"], ["h1"])
    gb.set_shape("a1", (1, 80)); gb.add_op("Add", ["h1", "b1"], ["a1"])
    gb.set_shape("s1", (1, 80)); gb.add_op("Sigmoid", ["a1"], ["s1"])
    gb.set_shape("h2", (1, 48)); gb.add_op("MatMul", ["s1", "w2"], ["h2"])
    gb.set_shape("a2", (1, 48)); gb.add_op("Add", ["h2", "b2"], ["a2"])
    gb.set_shape("r", (1, 48)); gb.add_op("Mul", ["a2", "x"], ["r"])
    gb.set_shape("h3", (1, 64)); gb.add_op("MatMul", ["r", "w3"], ["h3"])
    gb.set_shape("a3", (1, 64)); gb.add_op("Add", ["h3", "b3"], ["a3"])
    gb.set_shape("ln", (1, 64)); gb.add_op("LayerNormalization", ["a3", "ln_s", "ln_b"], ["ln"],
                                            axis=-1, epsilon=1e-5)
    gb.set_shape("y", (1, 64)); gb.add_op("Softmax", ["ln"], ["y"], axis=1)
    gb.add_output("y", (1, 64), "float32")
    g = gb.build(); g.weights.update(w)
    return g, x, w


def ref_topo_b(x, w):
    h1 = x @ w["w1"] + w["b1"]
    s1 = 1 / (1 + np.exp(-h1))
    r = (s1 @ w["w2"] + w["b2"]) * x
    a3 = r @ w["w3"] + w["b3"]
    mu = a3.mean(-1, keepdims=True)
    var = ((a3 - mu) ** 2).mean(-1, keepdims=True)
    ln = (a3 - mu) / np.sqrt(var + 1e-5) * w["ln_s"] + w["ln_b"]
    e = np.exp(ln - ln.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    rep = {"stage": "Z1", "title": "全新未见拓扑首次零编译实机验收", "kernel_dir": KDIR}
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        ga, xa, wa = build_topo_a()
        t0 = time.perf_counter()
        ya = rt.execute(ga, {"x": xa})["y"]
        first_a = time.perf_counter() - t0
        ra = ref_topo_a(xa, wa)
        s_a = rt.stats()

        t0 = time.perf_counter()
        rt.execute(ga, {"x": xa})
        warm_a = time.perf_counter() - t0

        # 任意换权重（同拓扑）
        ga2, xa2, wa2 = build_topo_a(seed=456)
        t0 = time.perf_counter()
        ya2 = rt.execute(ga2, {"x": xa2})["y"]
        swap_a = time.perf_counter() - t0
        ra2 = ref_topo_a(xa2, wa2)
        s_after_swap = rt.stats()

        # 全新拓扑 B（同 runtime 首次出现）
        gb, xb, wb = build_topo_b()
        t0 = time.perf_counter()
        yb = rt.execute(gb, {"x": xb})["y"]
        first_b = time.perf_counter() - t0
        rb = ref_topo_b(xb, wb)
        s_final = rt.stats()

        rep.update({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "vcl_loaded": "npux.vcl" in sys.modules,
            "compiler_backend_loaded": "npux.backends.npu" in sys.modules,
            "compile_calls": s_final["compile_calls"],
            "topo_a": {
                "desc": "40→96→40(SiLU+residual)→32→64(ReLU)",
                "first_run_s": round(first_a, 4),
                "second_run_s": round(warm_a, 4),
                "graphs_loaded_after_first": s_a["graphs_loaded"],
                "kernel_calls_after_first": s_a["kernel_calls"],
                "cos": _cos(ya, ra),
                "maxabs": float(np.abs(ya - ra).max()),
                "weight_swap_s": round(swap_a, 4),
                "weight_swap_cos": _cos(ya2, ra2),
                "weight_swap_graphs_loaded": s_after_swap["graphs_loaded"],
            },
            "topo_b": {
                "desc": "48→80→48(Sigmoid*x)→64→LayerNorm→Softmax",
                "first_run_s": round(first_b, 4),
                "cos": _cos(yb, rb),
                "maxabs": float(np.abs(yb - rb).max()),
                "prob_sum": float(yb.sum()),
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