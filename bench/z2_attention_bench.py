"""Z2 Attention 实机验收：未见的 Tiny Transformer 注意力块首次零编译。

拓扑（全部此前未编译过）：
  x(1,4,32) → Q/K/V 线性 → 多头拆分(2×16) → QK^T/scale/Softmax/×V →
  Transpose/Reshape → O 投影 → 残差 → LN(32) → MLP(64, GELU/Erf) → 残差 → LN(32)
只加载 artifacts/zero_kernels 的预编译内核，运行期不 import npux.vcl。
跑法：
    .\\.venv\\Scripts\\python.exe bench\\z2_attention_bench.py --json docs\\z2_attention_bench.json
"""

from __future__ import annotations

import argparse
import json
import math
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


def _ln(x, s, b, eps=1e-5):
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * s.reshape(-1)[None, None, :] + b.reshape(-1)[None, None, :]


def _gelu(x):
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def build_attention(seed=2027):
    rng = np.random.default_rng(seed)
    B, T, D, H, DH, FF = 1, 4, 32, 2, 16, 64
    x = _f32(rng.standard_normal((B, T, D)))

    def mat(shape, scale=0.16):
        return _f32(rng.standard_normal(shape) * scale)

    def vec(n, scale=0.05):
        return _f32(rng.standard_normal(n) * scale)

    w = {
        "wq": mat((D, D)), "bq": vec(D),
        "wk": mat((D, D)), "bk": vec(D),
        "wv": mat((D, D)), "bv": vec(D),
        "wo": mat((D, D)), "bo": vec(D),
        "ln1_s": _f32(rng.uniform(0.8, 1.2, D)), "ln1_b": vec(D),
        "w1": mat((D, FF)), "b1": vec(FF),
        "w2": mat((FF, D)), "b2": vec(D),
        "ln2_s": _f32(rng.uniform(0.8, 1.2, D)), "ln2_b": vec(D),
        "scale": _f32(np.array([1.0 / math.sqrt(DH)], np.float32)),
        "inv_sqrt2": _f32(np.array([1.0 / math.sqrt(2.0)], np.float32)),
        "one": _f32(np.array([1.0], np.float32)),
        "half": _f32(np.array([0.5], np.float32)),
    }

    gb = GraphBuilder("z2_tiny_attention")

    def op(t, ins, outs, out_shape, **attrs):
        gb.set_shape(outs[0], tuple(out_shape), "float32")
        gb.add_op(t, ins, outs, **attrs)

    gb.add_input("x", (B, T, D), "float32")
    for name, bname in (("q", "bq"), ("k", "bk"), ("v", "bv")):
        op("MatMul", ["x", f"w{name}"], [f"{name}_lin"], (B, T, D))
        op("Add", [f"{name}_lin", bname], [name], (B, T, D))
        op("Reshape", [name], [f"{name}_h0"], (B, T, H, DH), shape=[B, T, H, DH])
        op("Transpose", [f"{name}_h0"], [f"{name}_h"], (B, H, T, DH), perm=[0, 2, 1, 3])
    op("Transpose", ["k_h"], ["kt"], (B, H, DH, T), perm=[0, 1, 3, 2])
    op("MatMul", ["q_h", "kt"], ["scores0"], (B, H, T, T))
    op("Mul", ["scores0", "scale"], ["scores"], (B, H, T, T))
    op("Softmax", ["scores"], ["probs"], (B, H, T, T), axis=-1)
    op("MatMul", ["probs", "v_h"], ["ctx0"], (B, H, T, DH))
    op("Transpose", ["ctx0"], ["ctx1"], (B, T, H, DH), perm=[0, 2, 1, 3])
    op("Reshape", ["ctx1"], ["ctx"], (B, T, D), shape=[B, T, D])
    op("MatMul", ["ctx", "wo"], ["o0"], (B, T, D))
    op("Add", ["o0", "bo"], ["o"], (B, T, D))
    op("Add", ["x", "o"], ["res1"], (B, T, D))
    op("LayerNormalization", ["res1", "ln1_s", "ln1_b"], ["ln1"], (B, T, D),
       axis=2, epsilon=1e-5)
    op("MatMul", ["ln1", "w1"], ["h1_0"], (B, T, FF))
    op("Add", ["h1_0", "b1"], ["h1"], (B, T, FF))
    op("Mul", ["h1", "inv_sqrt2"], ["g0"], (B, T, FF))
    op("Erf", ["g0"], ["g1"], (B, T, FF))
    op("Add", ["g1", "one"], ["g2"], (B, T, FF))
    op("Mul", ["h1", "g2"], ["g3"], (B, T, FF))
    op("Mul", ["g3", "half"], ["gelu"], (B, T, FF))
    op("MatMul", ["gelu", "w2"], ["h2_0"], (B, T, D))
    op("Add", ["h2_0", "b2"], ["h2"], (B, T, D))
    op("Add", ["ln1", "h2"], ["res2"], (B, T, D))
    op("LayerNormalization", ["res2", "ln2_s", "ln2_b"], ["y"], (B, T, D),
       axis=2, epsilon=1e-5)
    gb.add_output("y", (B, T, D), "float32")
    g = gb.build()
    g.weights.update(w)
    return g, x, w


def ref_attention(x, w):
    B, T, D, H, DH = 1, 4, 32, 2, 16
    x64 = x.astype(np.float64)

    def proj(xin, wname, bname):
        return xin @ w[wname].astype(np.float64) + w[bname].astype(np.float64)

    def split_heads(z):
        return z.reshape(B, T, H, DH).transpose(0, 2, 1, 3)

    qh, kh, vh = (split_heads(proj(x64, f"w{n}", f"b{n}")) for n in ("q", "k", "v"))
    sc = (qh @ kh.transpose(0, 1, 3, 2)) * float(w["scale"][0])
    p = _softmax(sc, axis=-1)
    ctxh = p @ vh
    ctx = ctxh.transpose(0, 2, 1, 3).reshape(B, T, D)
    o = ctx @ w["wo"].astype(np.float64) + w["bo"].astype(np.float64)
    ln1 = _ln(x64 + o, w["ln1_s"], w["ln1_b"])
    h1 = ln1 @ w["w1"].astype(np.float64) + w["b1"].astype(np.float64)
    h2 = _gelu(h1) @ w["w2"].astype(np.float64) + w["b2"].astype(np.float64)
    return _ln(ln1 + h2, w["ln2_s"], w["ln2_b"]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rep = {"stage": "Z2-2(Attention)", "title": "未见 Tiny Attention 块首次零编译实机验收",
           "kernel_dir": KDIR}
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        g, x, w = build_attention(seed=2027)
        t0 = time.perf_counter()
        y = rt.execute(g, {"x": x})["y"]
        first = time.perf_counter() - t0
        ref = ref_attention(x, w)
        s_first = rt.stats()

        t0 = time.perf_counter()
        y2 = rt.execute(g, {"x": x})["y"]
        second = time.perf_counter() - t0

        g2, x2, w2 = build_attention(seed=9917)
        t0 = time.perf_counter()
        y_w = rt.execute(g2, {"x": x2})["y"]
        swap_s = time.perf_counter() - t0
        ref_w = ref_attention(x2, w2)
        s_final = rt.stats()

        rep.update({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "vcl_loaded": "npux.vcl" in sys.modules,
            "compiler_backend_loaded": "npux.backends.npu" in sys.modules,
            "compile_calls": s_final["compile_calls"],
            "attention": {
                "desc": "x(1,4,32)→Q/K/V→heads(2×16)→QK^T/scale/Softmax/×V→O→res→LN32→MLP64(GELU)→res→LN32",
                "first_run_s": round(first, 4),
                "second_run_s": round(second, 4),
                "repeat_maxabs": float(np.abs(y - y2).max()),
                "graphs_loaded_after_first": s_first["graphs_loaded"],
                "kernel_calls_after_first": s_first["kernel_calls"],
                "load_seconds_after_first": s_first["load_seconds"],
                "cos": _cos(y, ref),
                "maxabs": float(np.abs(y - ref).max()),
                "weight_swap_s": round(swap_s, 4),
                "weight_swap_cos": _cos(y_w, ref_w),
                "weight_swap_maxabs": float(np.abs(y_w - ref_w).max()),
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