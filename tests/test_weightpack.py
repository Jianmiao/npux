"""WeightPack + SegmentGraph/RoutePlan 通用化 Phase 1 回归测试。"""

from __future__ import annotations

import json
import os

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from npux.dynamic import (
    CallableExecutor,
    DynamicModelRuntime,
    NPUExecutor,
    RoutePlan,
    SegmentGraph,
    SegmentGraphError,
    WeightPack,
    WeightPackError,
    build_dynamic_onnx,
    build_weightpack,
    run_pack,
)
from npux.dynamic import cli as dyn_cli


def _tiny_onnx(path, seed=7):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((4, 3)).astype(np.float32)
    b = rng.standard_normal((3,)).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3])
    out2 = helper.make_tensor_value_info("out2", TensorProto.FLOAT, [1, 3])
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["h"], name="mm"),
        helper.make_node("Add", ["h", "b"], ["out"], name="add"),
        helper.make_node("Add", ["out", "b"], ["out2"], name="add2"),
    ]
    g = helper.make_graph(
        nodes, "tiny", [x], [out, out2],
        initializer=[numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return w, b


def _tiny_ref(x, w, b):
    b16 = b.astype(np.float16).astype(np.float32)
    o1 = x @ w.astype(np.float16).astype(np.float32) + b16
    o2 = o1 + b16
    return o1, o2


def test_weightpack_roundtrip_and_runtime(tmp_path):
    model_path = str(tmp_path / "tiny.onnx")
    dyn_dir = tmp_path / "dyn"
    pack_dir = tmp_path / "pack_tiny"
    w, b = _tiny_onnx(model_path)
    manifest = build_dynamic_onnx(model_path, str(dyn_dir), log=lambda _s: None)

    pack = build_weightpack(
        os.path.join(str(dyn_dir), "manifest.json"),
        str(pack_dir),
        name="tiny-mlp",
        architecture="test-mlp",
        metadata={"owner": "unit-test"},
        transforms=[{"type": "dtype_cast", "to": "float16"}],
        log=lambda _s: None,
    )
    data = pack.data
    assert data["format"] == "npupack"
    assert data["pack_version"] == 1
    assert data["manifest_version"] == 1
    assert data["architecture"] == "test-mlp"
    assert data["name"] == "tiny-mlp"
    assert data["pool"] == "weights.bin"
    assert data["runtime_filled"] is False
    assert data["metadata"]["owner"] == "unit-test"
    assert data["transforms"][-1]["type"] == "dtype_cast"
    assert data["fingerprint"]
    assert os.path.isfile(os.path.join(str(pack_dir), "weights.bin"))
    seg0 = data["segments"][0]
    assert seg0["blob"].startswith("blobs/") and os.path.isfile(os.path.join(str(pack_dir), seg0["blob"]))
    # 打包不改变池内偏移布局
    orig_seg = manifest["segments"][0]
    assert [(x["name"], x["offset"], x["nbytes"]) for x in seg0["weights"]] == [
        (x["name"], x["offset"], x["nbytes"]) for x in orig_seg["weights"]
    ]

    vinfo = pack.validate()
    assert vinfo["segments"] == 1 and vinfo["tensors"] == 2
    info = pack.info()
    assert info["num_segments"] == 1 and info["architecture"] == "test-mlp"
    tens = {t["name"]: t for t in pack.tensors()}
    assert set(tens) == {"w", "b"}
    assert tens["w"]["shape"] == [4, 3] and tens["w"]["segment"] == seg0["name"]

    # pack.json 可由 DynamicModelRuntime 直接加载（目录与文件均可）
    x = np.array([[0.3, -1.2, 0.7, 0.05]], dtype=np.float32)
    ref1, ref2 = _tiny_ref(x, w, b)
    for path_arg in (pack.pack_path, str(pack_dir)):
        rt = DynamicModelRuntime(path_arg, log=lambda _s: None)
        try:
            assert rt.pack is not None and rt.architecture == "test-mlp"
            res = rt.run(x=x)
            np.testing.assert_allclose(res["out"], ref1, atol=2e-2, rtol=2e-2)
            np.testing.assert_allclose(res["out2"], ref2, atol=2e-2, rtol=2e-2)
        finally:
            rt.close()

    graph = SegmentGraph.from_pack(pack)
    assert graph.inputs == ["x"]
    assert graph.outputs == ["out", "out2"]
    assert graph.topo_order == [seg0["name"]]

    outs, stats = run_pack(pack.pack_path, {"x": x}, runtime_kwargs={"log": lambda _s: None})
    np.testing.assert_allclose(outs["out"], ref1, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(outs["out2"], ref2, atol=2e-2, rtol=2e-2)
    assert stats["record"][0]["device"] == "npu"


def test_weightpack_inplace_missing_pool_and_corruption(tmp_path):
    model_path = str(tmp_path / "tiny.onnx")
    dyn_dir = tmp_path / "dyn"
    _tiny_onnx(model_path)
    build_dynamic_onnx(model_path, str(dyn_dir), log=lambda _s: None)

    # 就地打包：不复制文件，只写 pack.json
    pack = build_weightpack(os.path.join(str(dyn_dir), "manifest.json"), None, log=lambda _s: None)
    assert pack.data["pool"] == "weights.bin"
    assert pack.data["segments"][0]["blob"] == "tiny.blob"
    assert pack.validate()["segments"] == 1

    # runtime_filled（SDXL 式运行时灌池）：默认拒绝，显式允许后生成标记
    mpath = os.path.join(str(dyn_dir), "manifest.json")
    with open(mpath, "r", encoding="utf-8") as f:
        m = json.load(f)
    m["pool"] = None
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(m, f)
    with pytest.raises(FileNotFoundError):
        build_weightpack(mpath, str(tmp_path / "pack_rf"), log=lambda _s: None)
    rf = build_weightpack(mpath, str(tmp_path / "pack_rf"), allow_missing_pool=True, log=lambda _s: None)
    assert rf.runtime_filled is True and rf.data["pool"] is None
    assert rf.validate()["runtime_filled"] is True

    # 校验能发现权重池大小不匹配 / 偏移越界 / blob 丢失
    bad = json.loads(json.dumps(pack.data))
    bad["pool_bytes"] = int(bad["pool_bytes"]) + 1
    (tmp_path / "bad").mkdir()
    with open(tmp_path / "bad" / "pack.json", "w", encoding="utf-8") as f:
        json.dump(bad, f)
    with pytest.raises(WeightPackError):
        WeightPack.load(str(tmp_path / "bad")).validate()

    bad2 = json.loads(json.dumps(pack.data))
    bad2["segments"][0]["weights"][0]["offset"] = bad2["pool_bytes"]
    (tmp_path / "bad2").mkdir()
    with open(tmp_path / "bad2" / "pack.json", "w", encoding="utf-8") as f:
        json.dump(bad2, f)
    with pytest.raises(WeightPackError):
        WeightPack.load(str(tmp_path / "bad2")).validate(check_files=False)

    pack_dir = tmp_path / "gone"
    pack_dir.mkdir()
    bad3 = json.loads(json.dumps(pack.data))
    bad3["segments"][0]["blob"] = "blobs/missing.blob"
    with open(pack_dir / "pack.json", "w", encoding="utf-8") as f:
        json.dump(bad3, f)
    with pytest.raises(WeightPackError):
        WeightPack.load(str(pack_dir)).validate()


def _dag_manifest():
    return {
        "name": "dag-test",
        "segments": [
            {"name": "seg_c", "inputs": [{"name": "h"}, {"name": "x"}],
             "outputs": [{"name": "z"}], "weights": []},
            {"name": "seg_b", "inputs": [{"name": "h"}],
             "outputs": [{"name": "y"}], "weights": []},
            {"name": "seg_a", "inputs": [{"name": "x"}],
             "outputs": [{"name": "h"}], "weights": []},
        ],
    }


def test_segment_graph_dag_and_route_plan():
    m = _dag_manifest()
    g = SegmentGraph.from_manifest(m)
    # 同层就绪段按 manifest 原始顺序稳定输出（manifest 中 seg_c 在 seg_b 前）
    assert g.topo_order == ["seg_a", "seg_c", "seg_b"]
    assert g.inputs == ["x"]
    assert g.outputs == ["z", "y"]

    def npu_fn(seg, feeds):
        if seg == "seg_a":
            return {"h": feeds["x"] * 2.0}
        if seg == "seg_c":
            return {"z": feeds["h"] + feeds["x"]}
        raise AssertionError(seg)

    def gpu_fn(seg, feeds):
        if seg == "seg_b":
            return {"y": feeds["h"] + 10.0}
        raise AssertionError(seg)

    rec = []
    plan = RoutePlan.from_obj({"default": "npu", "segments": {"seg_b": "gpu"}})
    outs = g.run(
        {"npu": CallableExecutor(npu_fn, "npu"), "gpu": CallableExecutor(gpu_fn, "gpu")},
        {"x": np.array([3.0], dtype=np.float32)},
        plan=plan,
        record=rec,
    )
    np.testing.assert_allclose(outs["y"], [16.0])
    np.testing.assert_allclose(outs["z"], [9.0])
    assert [(r["segment"], r["device"]) for r in rec] == [
        ("seg_a", "npu"), ("seg_c", "npu"), ("seg_b", "gpu")
    ]

    # 逐段直派 executor（键都是段名）
    outs2 = g.run(
        {"seg_a": CallableExecutor(npu_fn, "a"),
         "seg_b": CallableExecutor(gpu_fn, "b"),
         "seg_c": CallableExecutor(npu_fn, "c")},
        {"x": np.array([3.0], dtype=np.float32)},
    )
    np.testing.assert_allclose(outs2["y"], [16.0])

    # 缺输入 / 环 / 未知策略段 / 重复输出都要明确报错
    with pytest.raises(SegmentGraphError, match="缺少图输入"):
        g.run({"npu": CallableExecutor(npu_fn)}, {}, plan="npu")
    cyc = {"segments": [
        {"name": "a", "inputs": ["b"], "outputs": ["a"]},
        {"name": "b", "inputs": ["a"], "outputs": ["b"]},
    ]}
    with pytest.raises(SegmentGraphError, match="环"):
        SegmentGraph.from_manifest(cyc)
    with pytest.raises(SegmentGraphError, match="不存在"):
        g.run({"npu": CallableExecutor(npu_fn)}, {"x": np.array([1.0])},
              plan={"segments": {"nope": "gpu"}})
    dup = {"segments": [
        {"name": "a", "inputs": ["x"], "outputs": ["out"]},
        {"name": "b", "inputs": ["x"], "outputs": ["out"]},
    ]}
    with pytest.raises(SegmentGraphError, match="多个 segment"):
        SegmentGraph.from_manifest(dup)


def test_http_service_with_pluggable_executor(tmp_path):
    import threading
    import urllib.error
    import urllib.request

    from npux.dynamic.http_server import (
        PackHTTPServer,
        PackService,
        decode_arrays,
        encode_arrays,
    )

    model_path = str(tmp_path / "tiny.onnx")
    dyn_dir = tmp_path / "dyn"
    pack_dir = tmp_path / "pack_http"
    w, b = _tiny_onnx(model_path, seed=3)
    build_dynamic_onnx(model_path, str(dyn_dir), name="tiny-seg", log=lambda _s: None)
    pack = build_weightpack(os.path.join(str(dyn_dir), "manifest.json"), str(pack_dir),
                            log=lambda _s: None)

    def fake_exec(seg, feeds):
        assert seg == "tiny-seg"
        x = feeds["x"]
        w16 = w.astype(np.float16).astype(np.float32)
        b16 = b.astype(np.float16).astype(np.float32)
        o1 = x @ w16 + b16
        return {"out": o1, "out2": o1 + b16}

    svc = PackService(pack, executors={"npu": CallableExecutor(fake_exec)}, log=lambda _s: None)
    srv = PackHTTPServer(("127.0.0.1", 0), svc)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert json.loads(r.read())["status"] == "ok"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/info", timeout=5) as r:
            inf = json.loads(r.read())
            assert inf["pack"]["architecture"] == "onnx-dynamic"
            assert inf["graph"]["inputs"] == ["x"]
            assert inf["graph"]["outputs"] == ["out", "out2"]

        x = np.array([[0.3, -1.2, 0.7, 0.05]], dtype=np.float32)
        body = json.dumps({"inputs": encode_arrays({"x": x})}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/run", data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            res = json.loads(r.read())
        outs = decode_arrays(res["outputs"])
        ref1, ref2 = _tiny_ref(x, w, b)
        np.testing.assert_allclose(outs["out"], ref1, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(outs["out2"], ref2, atol=2e-2, rtol=2e-2)
        assert res["record"][0]["device"] == "npu"

        bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/run", data=b'{"inputs": {}}',
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(bad, timeout=5)
        assert ei.value.code == 400
        ei.value.close()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)
        svc.close()


def test_cli_export_info_and_run(tmp_path, capsys):
    model_path = str(tmp_path / "tiny.onnx")
    pack_dir = str(tmp_path / "cli_pack")
    w, b = _tiny_onnx(model_path, seed=11)
    rc = dyn_cli.main([
        "export-onnx", model_path, "--out-dir", pack_dir,
        "--name", "cli-tiny", "--architecture", "cli-mlp",
        "--weight-dtype", "float16", "--metadata", "suite=cli",
    ])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["name"] == "cli-tiny" and info["architecture"] == "cli-mlp"
    assert info["metadata"]["suite"] == "cli"

    x = np.array([[0.1, 0.2, -0.3, 0.4]], dtype=np.float32)
    x_path = str(tmp_path / "x.npy")
    out_dir = str(tmp_path / "out_dir")
    os.makedirs(out_dir, exist_ok=True)
    np.save(x_path, x)
    rc = dyn_cli.main([
        "run", os.path.join(pack_dir, "pack.json"),
        "--input", f"x={x_path}", "--out", out_dir, "--repeat", "1",
    ])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert set(summary["outputs"]) == {"out", "out2"}
    y_out = np.load(os.path.join(out_dir, "out.npy"))
    ref1, _ = _tiny_ref(x, w, b)
    np.testing.assert_allclose(y_out, ref1, atol=2e-2, rtol=2e-2)