"""Z27：覆盖门禁与覆盖矩阵回归（静态小样本，不依赖 NPU runtime 实跑）。"""
from __future__ import annotations

import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_coverage_gate_quick_sample_and_matrix_render():
    from bench.coverage_gate import evaluate_gate, render_matrix, run_gate

    report = run_gate(
        mode="quick",
        ids=["t0_sdxl_clip_block", "t0_sdxl_unet_conv", "t2_dynamic_nonzero"],
    )
    assert report["gate_passed"] is True, report["gate_errors"]
    assert report["gate_errors"] == []
    assert report["aggregate"]["models"] == 3
    assert report["aggregate"]["export_ok"] == 2
    assert report["aggregate"]["full_npu"] == 2
    assert report["aggregate"]["failure_stage_counts"] == {"dynamic_output": 1}
    text = render_matrix(report)
    assert "模型族 × 形状档 × 支持状态" in text
    assert "长期维护规则" in text
    assert "`t2_dynamic_nonzero`" in text
    assert "边界: dynamic_output" in text
    assert "全 NPU 静态覆盖" in text
    assert evaluate_gate(report["models"], run=False) == []


def test_coverage_gate_catches_fallback_and_compile_regressions():
    from bench.coverage_gate import evaluate_gate, run_gate

    report = run_gate(mode="quick", ids=["t0_sdxl_clip_block"])
    row = copy.deepcopy(report["models"][0])
    assert evaluate_gate([row], run=False) == []

    # 注入 fallback 节点 -> 静态门禁必须失败
    bad = copy.deepcopy(row)
    bad["fallback_nodes"] = 1
    bad["status"] = "partial"
    bad["node_coverage"] = 0.5
    errs = evaluate_gate([bad], run=False)
    assert any("非全 NPU 覆盖" in e for e in errs), errs

    # full 模式注入 compile_calls!=0 / vcl_loaded=True / 回退段 -> 必须失败
    full_bad = copy.deepcopy(row)
    full_bad["runtime"] = {
        "attempted": True,
        "ok": True,
        "compile_calls": 1,
        "vcl_loaded": True,
        "fallback_segments": 1,
        "finite": True,
        "cos": 0.9999,
        "maxabs": 0.001,
    }
    errs = evaluate_gate([full_bad], run=True)
    assert any("compile_calls" in e for e in errs), errs
    assert any("vcl_loaded" in e for e in errs), errs
    assert any("fallback_segments" in e for e in errs), errs

    # 已登记边界必须保持失败阶段，否则门禁报错
    boundary = {
        "id": "t2_dynamic_nonzero",
        "export_ok": True,
        "failure_stage": None,
    }
    assert any("已登记边界但导出成功" in e for e in evaluate_gate([boundary], run=False))