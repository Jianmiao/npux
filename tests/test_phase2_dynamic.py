"""Phase 2 通用化：跨设备 DAG、CPU/GPU ONNX 执行、回退与多段合并打包。"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from npux.dynamic.multi_export import build_segment_pack
from npux.dynamic.segment_graph import SegmentGraph, open_pack_executors, run_pack
from npux.dynamic.weightpack import WeightPack


def _require_onnx_backend():
    try:
        import openvino  # noqa: F401
        return "openvino"
    except Exception:  # noqa: BLE001
        pass
    try:
        import onnxruntime  # noqa: F401
        return "onnxruntime"
    except Exception:  # noqa: BLE001
        pytest.skip("需要 openvino 或 onnxruntime 才能执行 CPU/GPU ONNX segment")


def _has_gpu() -> bool:
    try:
        import openvino as ov

        return "GPU" in ov.Core().available_devices
    except Exception:  # noqa: BLE001
        return False


def _write_linear(path, in_name, out_name, in_dim, out_dim, seed, relu=False):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((in_dim, out_dim)).astype(np.float32)
    b = rng.standard_normal((out_dim,)).astype(np.float32)
    inp = helper.make_tensor_value_info(in_name, TensorProto.FLOAT, [1, in_dim])
    out = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, out_dim])
    nodes = [helper.make_node("MatMul", [in_name, "w"], ["mm"], name="mm"),
             helper.make_node("Add", ["mm", "b"], ["add"], name="add")]
    final = "add"
    if relu:
        nodes.append(helper.make_node("Relu", ["add"], ["act"], name="act"))
        final = "act"
    nodes.append(helper.make_node("Identity", [final], [out_name], name="out"))
    graph = helper.make_graph(
        nodes, f"seg_{out_name}", [inp], [out],
        initializer=[numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return w, b


def _make_two_segments(tmp_path):
    pa = str(tmp_path / "seg_a.onnx")
    pb = str(tmp_path / "seg_b.onnx")
    w1, b1 = _write_linear(pa, "x", "h", 4, 5, seed=1, relu=True)
    w2, b2 = _write_linear(pb, "h", "y", 5, 3, seed=2)
    return pa, pb, (w1, b1, w2, b2)


def _reference(x, params):
    w1, b1, w2, b2 = params
    h = np.maximum(x @ w1 + b1, 0).astype(np.float32)
    return (h @ w2 + b2).astype(np.float32)


def test_build_segment_pack_keeps_onnx_and_merges_pool(tmp_path):
    pa, pb, params = _make_two_segments(tmp_path)
    out_dir = str(tmp_path / "pack")
    pack = build_segment_pack(
        [{"onnx": pa, "name": "seg_a"}, {"onnx": pb, "name": "seg_b"}],
        out_dir,
        name="tiny_dag",
        log=lambda s: None,
    )
    info = pack.info()
    assert info["architecture"] == "generic-multi-segment"
    assert info["segments"] == ["seg_a", "seg_b"]
    assert info["onnx_segments"] == ["seg_a", "seg_b"]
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
    # 源 ONNX 与 blob 都在 pack 目录内，可移植
    for s in segs:
        assert os.path.isfile(os.path.join(out_dir, s["onnx"]))
        assert os.path.isfile(os.path.join(out_dir, s["blob"]))
    graph = SegmentGraph.from_manifest(pack.to_manifest())
    assert graph.inputs == ["x"]
    assert graph.outputs == ["y"]
    assert graph.topo_order == ["seg_a", "seg_b"]


def test_run_pack_cpu_gpu_and_mixed_plan(tmp_path):
    backend = _require_onnx_backend()
    pa, pb, params = _make_two_segments(tmp_path)
    out_dir = str(tmp_path / "pack")
    build_segment_pack([{"onnx": pa, "name": "seg_a"}, {"onnx": pb, "name": "seg_b"}],
                       out_dir, log=lambda s: None)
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

    if backend == "openvino" and _has_gpu():
        rec2: list[dict] = []
        out2, stats2 = run_pack(
            out_dir, {"x": x},
            plan={"seg_a": "cpu", "seg_b": "gpu"},
            record=rec2, fallback=None, log=lambda s: None,
        )
        assert [r["device"] for r in rec2] == ["cpu", "gpu"]
        assert stats2["devices"] == ["cpu", "gpu"]
        np.testing.assert_allclose(out2["y"], ref, atol=1e-2, rtol=1e-2)


def test_segment_graph_fallback_records_error(tmp_path):
    _require_onnx_backend()
    pa, pb, params = _make_two_segments(tmp_path)
    out_dir = str(tmp_path / "pack")
    pack = build_segment_pack(
        [{"onnx": pa, "name": "seg_a"}, {"onnx": pb, "name": "seg_b"}],
        out_dir, log=lambda s: None,
    )
    from npux.dynamic.onnx_executor import OnnxSegmentExecutor

    class FailExec:
        name = "npu"

        def run_segment(self, segment, feeds):
            raise RuntimeError("npu boom")

    x = np.ones((1, 4), dtype=np.float32)
    ref = _reference(x, params)
    graph = SegmentGraph.from_manifest(pack.to_manifest())
    fb = OnnxSegmentExecutor(pack, device="cpu")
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


def test_no_onnx_pack_raises_for_cpu_executor(tmp_path):
    _require_onnx_backend()
    pa, pb, _ = _make_two_segments(tmp_path)
    out_dir = str(tmp_path / "pack")
    pack = build_segment_pack(
        [{"onnx": pa, "name": "seg_a"}, {"onnx": pb, "name": "seg_b"}],
        out_dir, include_onnx=False, log=lambda s: None,
    )
    assert pack.info()["onnx_segments"] == []
    from npux.dynamic.onnx_executor import OnnxSegmentError, OnnxSegmentExecutor

    ex = OnnxSegmentExecutor(pack, device="cpu")
    try:
        with pytest.raises(OnnxSegmentError):
            ex.run_segment(pack.segments[0], {"x": np.ones((1, 4), dtype=np.float32)})
    finally:
        ex.close()


def test_cli_export_segments_and_run_cpu(tmp_path):
    _require_onnx_backend()
    pa, pb, params = _make_two_segments(tmp_path)
    out_dir = str(tmp_path / "pack_cli")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [sys.executable, "-m", "npux.dynamic.cli", "export-segments",
           "--out-dir", out_dir, "--segment", f"seg_a={pa}",
           "--segment", f"seg_b={pb}", "--name", "cli_dag"]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    info = json.loads(r.stdout)
    assert info["onnx_segments"] == ["seg_a", "seg_b"]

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
    _require_onnx_backend()
    pa, pb, params = _make_two_segments(tmp_path)
    out_dir = str(tmp_path / "pack_http")
    build_segment_pack([{"onnx": pa, "name": "seg_a"}, {"onnx": pb, "name": "seg_b"}],
                       out_dir, log=lambda s: None)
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


def test_export_onnx_pack_copies_source_onnx(tmp_path):
    _require_onnx_backend()
    pa, _, _ = _make_two_segments(tmp_path)
    from npux.dynamic.exporter import build_dynamic_onnx
    from npux.dynamic.weightpack import build_weightpack

    dyn_dir = str(tmp_path / "dyn")
    build_dynamic_onnx(pa, dyn_dir, log=lambda s: None)
    pack = build_weightpack(os.path.join(dyn_dir, "manifest.json"),
                            str(tmp_path / "single_pack"), log=lambda s: None)
    info = pack.info()
    assert info["onnx_segments"] == ["seg_a"]
    seg = pack.segments[0]
    assert seg["onnx"].replace("\\", "/") == "onnx/seg_a.onnx"
    assert os.path.isfile(os.path.join(pack.base_dir, seg["onnx"]))
    pack.validate()