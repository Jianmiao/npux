"""G6：泛化回归矩阵与 GPU Identity 权重别名回归。"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

from npux.backends.gpu import GpuBackend
from npux.ir import GraphBuilder

HAS_GPU = GpuBackend().available()


def _load_g6_module():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "bench", "g6_matrix.py")
    spec = importlib.util.spec_from_file_location("npux_g6_matrix", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_g6_matrix_cell_classification_and_summary():
    g6 = _load_g6_module()
    ref = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    ok = g6.make_cell(ref * 1.0001, ref)
    assert ok["ok"] is True and ok["status"] == "ok"
    assert ok["cos"] >= g6.COS_MIN

    bad = g6.make_cell(ref + 5.0, ref)
    assert bad["ok"] is False and bad["status"] == "fail"
    nan = g6.make_cell(np.array([[np.nan, 1.0]]), ref)
    assert nan["ok"] is False
    shape = g6.make_cell(np.zeros((3, 1), np.float32), ref)
    assert shape["ok"] is False and "shape mismatch" in shape["error"]

    result = {
        "models": [{"model": "tiny", "devices": {
            "cpu": {"status": "ok", "ok": True, "cos": 1.0, "median_ms": 1.0, "max_abs": 0.0},
            "npu": {"status": "ok", "ok": True, "cos": 0.9999, "median_ms": 0.5, "max_abs": 0.01},
        }}],
        "mixed_cases": [],
        "formats": [{"format": "onnx", "cells": {
            "cpu": {"status": "ok", "ok": True, "cos": 0.9999, "median_ms": 1.0, "max_abs": 0.01},
        }}],
        "fallback_probes": [{
            "probe": "abs_relu/gpu", "model": "abs_relu.onnx",
            "status": "expected_gap", "ok": None, "blocked_ops": ["Abs"],
            "error": "ClUnsupported: gpu_cl 不支持这些算子：['Abs']",
        }],
    }
    s = g6.summarize_result(result)
    assert s["green"] is True and s["passed"] == 3 and s["failed"] == 0
    assert s["expected_gaps"] == 1
    assert any(g["kind"] == "backend_unsupported" and g["op"] == "Abs" for g in s["gaps"])
    md = g6.render_markdown(result)
    assert "ALL GREEN" in md and "abs_relu/gpu" in md

    # 任一真实 cell 失败必须判红并写入 failed_cells；expected_gap 不抵消红线
    result["models"][0]["devices"]["npu"] = {
        "status": "fail", "ok": False, "error": "boom", "cos": None, "max_abs": None}
    s2 = g6.summarize_result(result)
    assert s2["green"] is False and s2["failed"] == 1
    assert "RED" in g6.render_markdown(result)


@pytest.mark.skipif(not HAS_GPU, reason="GPU 后端不可用")
def test_g6_gpu_identity_weight_alias_matmul_gemm_and_bias():
    """whisper 的 Identity(weight) 共享权重：GPU 必须直接别名常驻权重，结果对齐 numpy。"""
    rng = np.random.default_rng(11)
    W = rng.standard_normal((8, 4)).astype(np.float32)
    B = rng.standard_normal((4,)).astype(np.float32)
    Wt = rng.standard_normal((6, 4)).astype(np.float32)  # Gemm transB=1 的 (N,K) 权重

    gb = GraphBuilder("g6_gpu_identity_alias")
    gb.add_input("x", (2, 8), "float32")
    gb.add_weight("W", W)
    gb.add_weight("B", B)
    gb.add_weight("Wt", Wt)
    gb.add_op("Identity", ["W"], ["W_alias"], name="id_w")
    gb.set_shape("W_alias", (8, 4), "float32")
    gb.add_op("Identity", ["B"], ["B_alias"], name="id_b")
    gb.set_shape("B_alias", (4,), "float32")
    gb.add_op("Identity", ["Wt"], ["Wt_alias"], name="id_wt")
    gb.set_shape("Wt_alias", (6, 4), "float32")
    gb.add_op("MatMul", ["x", "W_alias"], ["t"], name="mm")
    gb.set_shape("t", (2, 4), "float32")
    gb.add_op("Add", ["t", "B_alias"], ["y1"], name="add")
    gb.set_shape("y1", (2, 4), "float32")
    gb.add_op("Gemm", ["t", "Wt_alias"], ["y2"], name="gemm_tb", transB=1)
    gb.set_shape("y2", (2, 6), "float32")
    gb.add_output("y1", (2, 4), "float32")
    gb.add_output("y2", (2, 6), "float32")
    graph = gb.build()

    cg = GpuBackend().compile(graph)
    try:
        ex = cg.exec
        assert len(ex._skip) >= 3
        assert ex._w_alias.get("W_alias") == "W"
        assert ex._w_alias.get("B_alias") == "B"
        assert ex._w_alias.get("Wt_alias") == "Wt"
        x = rng.standard_normal((2, 8)).astype(np.float32)
        out = cg.run({"x": x})
        t = x @ W
        np.testing.assert_allclose(out["y1"], t + B, atol=5e-3, rtol=5e-3)
        np.testing.assert_allclose(out["y2"], t @ Wt.T, atol=5e-3, rtol=5e-3)
    finally:
        cg.close()