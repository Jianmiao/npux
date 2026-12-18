"""Phase 2 通用化：跨设备 DAG、自研 IR CPU/GPU 执行、回退与多段合并打包。

全程使用 npux.ir.Graph 与原生 IR JSON，不依赖 ONNX / OpenVINO / ONNX Runtime。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from npux.ir import GraphBuilder
from npux.ir.serialize import save_graph
from npux.dynamic.multi_export import build_segment_pack
from npux.dynamic.segment_graph import SegmentGraph, run_pack


def _has_gpu() -> bool:
    try:
        from npux.backends.gpu import GpuBackend

        return GpuBackend().available()
    except Exception:  # noqa: BLE001
        return False


def _linear_graph(name, in_name, out_name, in_dim, out_dim, seed, relu=False):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((in_dim, out_dim)).astype(np.float32)
    b = rng.standard_normal((out_dim,)).astype(np.float32)
    gb = GraphBuilder(name)
    gb.add_input(in_name, (1, in_dim), "float32")
    gb.add_weight("w", w)
    gb.add_weight("b", b)
    gb.add_op("MatMul", [in_name, "w"], ["mm"], name="mm")
    gb.set_shape("mm", (1, out_dim), "float32")
    if relu:
        gb.add_op("Add", ["mm", "b"], ["add"], name="add")
        gb.set_shape("add", (1, out_dim), "float32")
        gb.add_op("Relu", ["add"], [out_name], name="act")
    else:
        gb.add_op("Add", ["mm", "b"], [out_name], name="add")
    gb.set_shape(out_name, (1, out_dim), "float32")
    gb.add_output(out_name, (1, out_dim), "float32")
    return gb.build(), w, b


def _make_two_segments():
    ga, w1, b1 = _linear_graph("seg_a", "x", "h", 4, 5, seed=1, relu=True)
    gb, w2, b2 = _linear_graph("seg_b", "h", "y", 5, 3, seed=2)
    return ga, gb, (w1, b1, w2, b2)


def _reference(x, params):
    w1, b1, w2, b2 = params
    h = np.maximum(x @ w1 + b1, 0).astype(np.float32)
    return (h @ w2 + b2).astype(np.float32)


def _build_tiny_pack(tmp_path, name="pack", **kwargs):
    ga, gb, params = _make_two_segments()
    out_dir = str(tmp_path / name)
    pack = build_segment_pack(
        [{"graph": ga, "name": "seg_a"}, {"graph": gb, "name": "seg_b"}],
        out_dir,
        weight_dtype="float32",
        log=lambda s: None,
        **kwargs,
    )
    return pack, out_dir, params


def test_build_segment_pack_keeps_ir_and_merges_pool(tmp_path):
    pack, out_dir, _ = _build_tiny_pack(tmp_path, name="pack")
    info = pack.info()
    assert info["architecture"] == "generic-multi-segment"
    assert info["segments"] == ["seg_a", "seg_b"]
    assert info["ir_segments"] == ["seg_a", "seg_b"]
    assert info["num_tensors"] == 4
    pack.validate()

    # 权重名已加 <segment>:: 前缀，池内偏移不重叠且 256B 对齐
    segs = pack.data["segments"]
    names = [w["name"] for s in segs for w in s["weights"]]
    assert all("::" in n for n in names)
    assert len(set(names)) == 4
    spans = sorted((w["offset"], w["offset"] + w["nbytes"]) for w in pack.tensors())
    for (_, e1), (s2, _e2) in zip(spans, spans[1:]):
        assert s2 >= e1
    assert all(s % 256 == 0 for s, _ in spans)
    # 源 IR JSON 与 blob 都在 pack 目录内，可移植；不再保存 ONNX
    for s in segs:
        assert os.path.isfile(os.path.join(out_dir, s["ir"]))
        assert os.path.isfile(os.path.join(out_dir, s["blob"]))
        assert "onnx" not in s
    graph = SegmentGraph.from_manifest(pack.to_manifest())
    assert graph.inputs == ["x"]
    assert graph.outputs == ["y"]
    assert graph.topo_order == ["seg_a", "seg_b"]


def test_run_pack_cpu_gpu_and_mixed_plan(tmp_path):
    pack, out_dir, params = _build_tiny_pack(tmp_path, name="pack_run")
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, 4)).astype(np.float32)
    ref = _reference(x, params)

    rec: list[dict] = []
    out, stats = run_pack(out_dir, {"x": x}, plan="cpu", record=rec,
                          fallback=None, log=lambda s: None)
    assert [r["segment"] for r in rec] == ["seg_a", "seg_b"]
    assert all(r["device"] == "cpu" for r in rec)
    assert stats["devices"] == ["cpu"]
    np.testing.assert_allclose(out["y"], ref, atol=1e-4, rtol=1e-4)

    if _has_gpu():
        rec2: list[dict] = []
        out2, stats2 = run_pack(
            out_dir, {"x": x},
            plan={"seg_a": "cpu", "seg_b": "gpu"},
            record=rec2, fallback=None, log=lambda s: None,
        )
        assert [r["device"] for r in rec2] == ["cpu", "gpu"]
        assert stats2["devices"] == ["cpu", "gpu"]
        np.testing.assert_allclose(out2["y"], ref, atol=5e-3, rtol=5e-3)


def test_segment_graph_fallback_records_error(tmp_path):
    pack, out_dir, params = _build_tiny_pack(tmp_path, name="pack_fb")
    from npux.dynamic.ir_executor import IRSegmentExecutor

    class FailExec:
        name = "npu"

        def run_segment(self, segment, feeds):
            raise RuntimeError("npu boom")

    x = np.ones((1, 4), dtype=np.float32)
    ref = _reference(x, params)
    graph = SegmentGraph.from_manifest(pack.to_manifest())
    fb = IRSegmentExecutor(pack, device="cpu")
    rec: list[dict] = []
    try:
        out = graph.run({"npu": FailExec()}, {"x": x}, plan="npu",
                        record=rec, fallback=fb)
    finally:
        fb.close()
    assert len(rec) == 2
    for r in rec:
        assert r["device"] == "cpu"
        assert r["fallback_from"] == "npu"
        assert "RuntimeError: npu boom" in r["fallback_error"]
    np.testing.assert_allclose(out["y"], ref, atol=1e-4, rtol=1e-4)


def test_no_ir_pack_raises_for_cpu_executor(tmp_path):
    pack, out_dir, _ = _build_tiny_pack(tmp_path, name="pack_noir", include_ir=False)
    assert pack.info()["ir_segments"] == []
    from npux.dynamic.ir_executor import IRSegmentError, IRSegmentExecutor

    ex = IRSegmentExecutor(pack, device="cpu")
    try:
        with pytest.raises(IRSegmentError):
            ex.run_segment(pack.segments[0], {"x": np.ones((1, 4), dtype=np.float32)})
    finally:
        ex.close()


def test_cli_export_segments_and_run_cpu(tmp_path):
    ga, gb, params = _make_two_segments()
    pa = str(tmp_path / "seg_a.graph.json")
    pb = str(tmp_path / "seg_b.graph.json")
    save_graph(ga, pa)
    save_graph(gb, pb)
    out_dir = str(tmp_path / "pack_cli")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [sys.executable, "-m", "npux.dynamic.cli", "export-segments",
           "--out-dir", out_dir, "--weight-dtype", "float32",
           "--segment", f"seg_a={pa}", "--segment", f"seg_b={pb}",
           "--name", "cli_dag"]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    info = json.loads(r.stdout)
    assert info["ir_segments"] == ["seg_a", "seg_b"]

    x = np.random.default_rng(5).standard_normal((1, 4)).astype(np.float32)
    x_path = str(tmp_path / "x.npy")
    y_path = str(tmp_path / "y.npy")
    np.save(x_path, x)
    cmd = [sys.executable, "-m", "npux.dynamic.cli", "run", out_dir,
           "--plan", "cpu", "--input", f"x={x_path}", "--out", y_path,
           "--fallback", "none"]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)
    assert summary["devices"] == ["cpu"]
    assert [e["device"] for e in summary["record"]] == ["cpu", "cpu"]
    np.testing.assert_allclose(np.load(y_path), _reference(x, params), atol=1e-4, rtol=1e-4)


def test_http_service_cpu_lazy_no_npu_runtime(tmp_path):
    pack, out_dir, params = _build_tiny_pack(tmp_path, name="pack_http")
    from npux.dynamic.http_server import PackService

    svc = PackService(out_dir, plan="cpu", log=lambda s: None)
    try:
        x = np.random.default_rng(9).standard_normal((1, 4)).astype(np.float32)
        outs, meta = svc.run({"x": x})
        assert svc.runtime is None
        assert [e["device"] for e in meta["record"]] == ["cpu", "cpu"]
        np.testing.assert_allclose(outs["y"], _reference(x, params), atol=1e-4, rtol=1e-4)
    finally:
        svc.close()


def test_export_ir_pack_copies_native_graph(tmp_path):
    ga, _, _ = _make_two_segments()
    from npux.dynamic.exporter import build_dynamic_graph
    from npux.dynamic.weightpack import build_weightpack

    dyn_dir = str(tmp_path / "dyn")
    build_dynamic_graph(ga, dyn_dir, name="seg_a", weight_dtype="float32", log=lambda s: None)
    pack = build_weightpack(os.path.join(dyn_dir, "manifest.json"),
                            str(tmp_path / "single_pack"), log=lambda s: None)
    info = pack.info()
    assert info["ir_segments"] == ["seg_a"]
    seg = pack.segments[0]
    assert seg["ir"].replace("\\", "/") == "ir/seg_a.json"
    assert os.path.isfile(os.path.join(pack.base_dir, seg["ir"]))
    assert "onnx" not in seg
    pack.validate()