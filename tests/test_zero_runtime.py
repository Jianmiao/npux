"""零编译运行时（npux.zero_runtime）回归测试。

验证三件事：
1. 预编译算子内核库可加载，任意权重/任意新拓扑由 host 分块组合执行，不触发编译；
2. 换权重或换未见过的拓扑不增加已加载内核图，compile_calls 恒为 0；
3. 新进程只 import npux.zero_runtime 时不会把 npux.vcl 拉进进程。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(KDIR, "manifest.json")),
    reason="未发现 artifacts/zero_kernels/manifest.json（开发期运行 bench/build_zero_kernels.py）",
)


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _np_unary(kind, x):
    if kind == "Relu":
        return np.maximum(x, 0.0)
    if kind == "Sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if kind == "Tanh":
        return np.tanh(x)
    if kind == "Silu":
        return x / (1.0 + np.exp(-x))
    raise AssertionError(kind)


def _build_unseen_graph_a(seed=123):
    """未见过的拓扑 A：40 → 96 → 40（SiLU + 残差）→ 32 → 64（ReLU）。"""
    rng = np.random.default_rng(seed)
    x = _f32(rng.standard_normal((1, 40)))
    w = {
        "w1": _f32(rng.standard_normal((40, 96)) * 0.12), "b1": _f32(rng.standard_normal(96) * 0.05),
        "w2": _f32(rng.standard_normal((96, 40)) * 0.12), "b2": _f32(rng.standard_normal(40) * 0.05),
        "w3": _f32(rng.standard_normal((40, 32)) * 0.12), "b3": _f32(rng.standard_normal(32) * 0.05),
        "w4": _f32(rng.standard_normal((32, 64)) * 0.12), "b4": _f32(rng.standard_normal(64) * 0.05),
    }
    from npux.ir import GraphBuilder
    gb = GraphBuilder("unseen_topo_a")
    gb.add_input("x", (1, 40), "float32")
    gb.set_shape("h1", (1, 96)); gb.add_op("MatMul", ["x", "w1"], ["h1"])
    gb.set_shape("a1", (1, 96)); gb.add_op("Add", ["h1", "b1"], ["a1"])
    gb.set_shape("s1", (1, 96)); gb.add_op("Silu", ["a1"], ["s1"])
    gb.set_shape("h2", (1, 40)); gb.add_op("MatMul", ["s1", "w2"], ["h2"])
    gb.set_shape("a2", (1, 40)); gb.add_op("Add", ["h2", "b2"], ["a2"])
    gb.set_shape("r", (1, 40)); gb.add_op("Add", ["a2", "x"], ["r"])
    gb.set_shape("h3", (1, 32)); gb.add_op("MatMul", ["r", "w3"], ["h3"])
    gb.set_shape("a3", (1, 32)); gb.add_op("Add", ["h3", "b3"], ["a3"])
    gb.set_shape("h4", (1, 64)); gb.add_op("MatMul", ["a3", "w4"], ["h4"])
    gb.set_shape("a4", (1, 64)); gb.add_op("Add", ["h4", "b4"], ["a4"])
    gb.set_shape("y", (1, 64)); gb.add_op("Relu", ["a4"], ["y"])
    gb.add_output("y", (1, 64), "float32")
    g = gb.build()
    g.weights.update(w)
    return g, x, w


def _ref_a(x, w):
    h1 = x @ w["w1"] + w["b1"]
    s1 = _np_unary("Silu", h1)
    r = s1 @ w["w2"] + w["b2"] + x
    h3 = r @ w["w3"] + w["b3"]
    y = _np_unary("Relu", h3 @ w["w4"] + w["b4"])
    return y


def _build_unseen_graph_b(seed=777):
    """未见过的拓扑 B：48 → 80 → 48（Sigmoid 残差）→ 64 → LayerNorm → Softmax。"""
    rng = np.random.default_rng(seed)
    x = _f32(rng.standard_normal((1, 48)))
    w = {
        "w1": _f32(rng.standard_normal((48, 80)) * 0.10), "b1": _f32(rng.standard_normal(80) * 0.04),
        "w2": _f32(rng.standard_normal((80, 48)) * 0.10), "b2": _f32(rng.standard_normal(48) * 0.04),
        "w3": _f32(rng.standard_normal((48, 64)) * 0.10), "b3": _f32(rng.standard_normal(64) * 0.04),
        "ln_s": _f32(rng.uniform(0.8, 1.2, 64)), "ln_b": _f32(rng.standard_normal(64) * 0.02),
    }
    from npux.ir import GraphBuilder
    gb = GraphBuilder("unseen_topo_b")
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
    g = gb.build()
    g.weights.update(w)
    return g, x, w


def _ref_b(x, w):
    h1 = x @ w["w1"] + w["b1"]
    s1 = _np_unary("Sigmoid", h1)
    r = (s1 @ w["w2"] + w["b2"]) * x
    a3 = r @ w["w3"] + w["b3"]
    mu = a3.mean(-1, keepdims=True)
    var = ((a3 - mu) ** 2).mean(-1, keepdims=True)
    ln = (a3 - mu) / np.sqrt(var + 1e-5) * w["ln_s"] + w["ln_b"]
    e = np.exp(ln - ln.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def test_manifest_kernel_library_metadata():
    doc = json.load(open(os.path.join(KDIR, "manifest.json"), encoding="utf-8"))
    assert doc["format"] == 1
    assert doc["tile"] == {"vec": 64, "k": 64, "n": 64}
    kinds = {v["kind"] for v in doc["kernels"].values()}
    assert {"linear", "add", "sub", "mul", "relu", "silu", "sigmoid", "tanh",
            "softmax", "layernorm"} <= kinds
    for key, rec in doc["kernels"].items():
        assert rec["file"].endswith(".blob")
        assert len(rec["sha256"]) == 64


def test_unseen_topologies_zero_compile_and_weight_swap():
    from npux.ir import GraphBuilder
    from npux.zero_runtime import UnsupportedOpError, ZeroCompileRuntime

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        ga, xa, wa = _build_unseen_graph_a()
        ya = rt.execute(ga, {"x": xa})["y"]
        ra = _ref_a(xa, wa)
        assert ya.shape == (1, 64)
        assert _cos(ya, ra) > 0.9999
        assert float(np.abs(ya - ra).max()) < 5e-3
        s1 = rt.stats()
        assert s1["compile_calls"] == 0
        assert s1["graphs_loaded"] == 4  # linear/add/silu/relu 按需加载
        calls_after_a = s1["kernel_calls"]
        assert calls_after_a > 0

        # 同拓扑换任意权重：不加载新内核图、不编译，输出跟随新权重变化
        ga2, xa2, wa2 = _build_unseen_graph_a(seed=456)
        ya2 = rt.execute(ga2, {"x": xa2})["y"]
        ra2 = _ref_a(xa2, wa2)
        assert _cos(ya2, ra2) > 0.9999
        assert float(np.abs(ya - ra2).max()) > 1e-3
        assert rt.stats()["graphs_loaded"] == s1["graphs_loaded"]
        assert rt.stats()["compile_calls"] == 0

        # 全新拓扑 B（不同宽度/激活/残差/LN/Softmax）：首次运行也不编译
        gb, xb, wb = _build_unseen_graph_b()
        yb = rt.execute(gb, {"x": xb})["y"]
        rb = _ref_b(xb, wb)
        assert yb.shape == (1, 64)
        assert abs(float(yb.sum()) - 1.0) < 2e-3
        assert _cos(yb, rb) > 0.9999
        assert float(np.abs(yb - rb).max()) < 5e-3
        s2 = rt.stats()
        assert s2["compile_calls"] == 0
        assert s2["graphs_loaded"] == 8  # +sigmoid/mul/layernorm/softmax 共 4 个新 kind
        assert s2["kernel_calls"] > calls_after_a

        # 未覆盖算子（Erf）明确失败，不偷偷编译/回退
        bad = GraphBuilder("unsupported")
        bad.add_input("x", (1, 64), "float32")
        bad.set_shape("y", (1, 64), "float32")
        bad.add_op("Erf", ["x"], ["y"])
        bad.add_output("y", (1, 64), "float32")
        with pytest.raises(UnsupportedOpError):
            rt.execute(bad.build(), {"x": np.zeros((1, 64), np.float32)})
        assert rt.stats()["compile_calls"] == 0

        # 宽维度非 64 的 LayerNormalization 应显式报边界，不静默给错误结果
        bad2 = GraphBuilder("ln_width_32")
        bad2.add_input("x", (1, 32), "float32")
        bad2.add_input("s", (32,), "float32")
        bad2.add_input("b", (32,), "float32")
        bad2.set_shape("y", (1, 32), "float32")
        bad2.add_op("LayerNormalization", ["x", "s", "b"], ["y"], axis=-1, epsilon=1e-5)
        bad2.add_output("y", (1, 32), "float32")
        with pytest.raises(UnsupportedOpError):
            rt.execute(bad2.build(), {"x": np.zeros((1, 32), np.float32),
                                      "s": np.ones(32, np.float32),
                                      "b": np.zeros(32, np.float32)})
    finally:
        rt.close()


def test_isolated_process_never_imports_vcl():
    code = r"""
import json, sys, numpy as np
sys.path.insert(0, r"%s")
from npux.zero_runtime import ZeroCompileRuntime
from npux.ir import GraphBuilder
rt = ZeroCompileRuntime(kernel_dir=r"%s")
gb = GraphBuilder("iso_tiny")
gb.add_input("x", (1, 32), "float32")
gb.set_shape("h", (1, 64), "float32"); gb.add_op("MatMul", ["x", "w"], ["h"])
gb.set_shape("a", (1, 64), "float32"); gb.add_op("Add", ["h", "b"], ["a"])
gb.set_shape("y", (1, 64), "float32"); gb.add_op("Relu", ["a"], ["y"])
gb.add_output("y", (1, 64), "float32")
g = gb.build()
rng = np.random.default_rng(7)
x = rng.standard_normal((1, 32), dtype=np.float32)
w = rng.standard_normal((32, 64), dtype=np.float32)
b = rng.standard_normal(64, dtype=np.float32)
g.weights.update({"w": w, "b": b})
y = rt.execute(g, {"x": x})["y"]
ref = np.maximum(x @ w + b, 0)
cos = float((y.ravel() @ ref.ravel()) / (np.linalg.norm(y) * np.linalg.norm(ref) + 1e-12))
st = rt.stats()
print(json.dumps({
    "vcl_loaded": "npux.vcl" in sys.modules,
    "compiler_loaded": any(k in sys.modules for k in ("npux.vcl", "npux.backends.npu")),
    "compile_calls": st["compile_calls"],
    "kernel_calls": st["kernel_calls"],
    "cos": cos,
}))
rt.close()
""" % (ROOT, KDIR)
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    cp = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                        capture_output=True, text=True, timeout=120)
    assert cp.returncode == 0, cp.stderr
    rec = json.loads(cp.stdout.strip().splitlines()[-1])
    assert rec["vcl_loaded"] is False
    assert rec["compiler_loaded"] is False
    assert rec["compile_calls"] == 0
    assert rec["kernel_calls"] > 0
    assert rec["cos"] > 0.9999