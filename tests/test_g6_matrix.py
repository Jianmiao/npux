"""G6：泛化回归矩阵判据与汇总报表。"""
from __future__ import annotations

import importlib.util
import os

import numpy as np


def _load_g6_module():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "bench", "g6_matrix.py")
    spec = importlib.util.spec_from_file_location("npux_g6_matrix", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_g6_matrix_cell_classification_and_summary():
    g6 = _load_g6_module()
    assert g6.DEVICES == ("cpu", "npu")
    assert g6.PLAN_NAMES == ("cpu", "npu", "mixed")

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
            "probe": "abs_relu/auto", "model": "abs_relu.onnx",
            "status": "expected_fallback", "ok": True,
            "segments": [{"backend": "cpu", "ops": ["Abs"]},
                         {"backend": "npu", "ops": ["Relu", "Add"]}],
            "fallback_ops": ["Abs"], "cos": 0.9999, "max_abs": 0.001,
        }],
    }
    s = g6.summarize_result(result)
    assert s["green"] is True and s["passed"] == 3 and s["failed"] == 0
    assert s["expected_gaps"] == 0 and s["expected_fallbacks"] == 1
    assert any(g["kind"] == "runtime_fallback" and g["op"] == "Abs" for g in s["gaps"])
    md = g6.render_markdown(result)
    assert "ALL GREEN" in md and "abs_relu/auto" in md
    assert "| GPU |" not in md

    # 任一真实 cell 失败必须判红并写入 failed_cells
    result["models"][0]["devices"]["npu"] = {
        "status": "fail", "ok": False, "error": "boom", "cos": None, "max_abs": None}
    s2 = g6.summarize_result(result)
    assert s2["green"] is False and s2["failed"] == 1
    assert "RED" in g6.render_markdown(result)