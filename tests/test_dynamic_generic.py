"""通用动态权重后端回归测试（方案 2 通用化，原生 IR 前端）。"""

from __future__ import annotations

import os

import numpy as np

from npux.dynamic import DynamicModelRuntime, build_dynamic_graph
from npux.dynamic.manifest import ALIGN
from npux.ir import GraphBuilder


def _tiny_graph(seed=7):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((4, 3)).astype(np.float32)
    b = rng.standard_normal((3,)).astype(np.float32)
    gb = GraphBuilder("tiny")
    gb.add_input("x", (1, 4), "float32")
    gb.add_weight("w", w)
    gb.add_weight("b", b)
    gb.set_shape("h", (1, 3), "float32")
    gb.add_op("MatMul", ["x", "w"], ["h"], name="mm")
    gb.set_shape("out", (1, 3), "float32")
    gb.add_op("Add", ["h", "b"], ["out"], name="add")
    gb.set_shape("out2", (1, 3), "float32")
    gb.add_op("Add", ["out", "b"], ["out2"], name="add2")
    gb.add_output("out", (1, 3), "float32")
    gb.add_output("out2", (1, 3), "float32")
    return gb.build(), w, b


def test_dynamic_ir_tiny_multiaoutput_and_pool_update(tmp_path):
    out_dir = str(tmp_path / "dyn")
    graph, w, b = _tiny_graph()
    manifest = build_dynamic_graph(graph, out_dir, log=lambda s: None)

    seg = manifest["segments"][0]
    assert [m["name"] for m in seg["inputs"]] == ["x"]
    assert [m["name"] for m in seg["outputs"]] == ["out", "out2"]
    assert {x["name"] for x in seg["weights"]} == {"w", "b"}
    assert all(x["offset"] % ALIGN == 0 for x in seg["weights"])
    assert manifest["pool_bytes"] >= manifest["total_weight_bytes"]
    assert os.path.exists(os.path.join(out_dir, "weights.bin"))

    x = np.array([[0.3, -1.2, 0.7, 0.05]], dtype=np.float32)
    ref = (x @ w.astype(np.float16).astype(np.float32) + b.astype(np.float16).astype(np.float32))
    ref2 = ref + b.astype(np.float16).astype(np.float32)

    rt = DynamicModelRuntime(os.path.join(out_dir, "manifest.json"), log=lambda s: None)
    try:
        res = rt.run(x=x)
        assert isinstance(res, dict)
        assert set(res) == {"out", "out2"}
        assert res["out"].shape == (1, 3)
        np.testing.assert_allclose(res["out"], ref, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(res["out2"], ref2, atol=2e-2, rtol=2e-2)
        wv = rt.weight_view("w")
        assert wv.shape == (4, 3)
        assert wv.ctypes.data == rt.pool_address + next(
            x["offset"] for x in seg["weights"] if x["name"] == "w")
        np.testing.assert_array_equal(wv, w.astype(np.float16))

        rt.set_weight("w", np.zeros((4, 3), dtype=np.float32))
        assert bool(np.all(rt.weight_view("w") == 0))
        res_zero = rt.run(x)
        b16 = b.astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(res_zero["out"], np.broadcast_to(b16, (1, 3)), atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(res_zero["out2"], np.broadcast_to(2 * b16, (1, 3)), atol=2e-2, rtol=2e-2)
    finally:
        rt.close()


def test_dynamic_runtime_weight_port_alias_and_optional_input_shape(tmp_path):
    """SDXL legacy 适配路径：manifest 全局权重名 != blob 端口名，且激活 shape 可省略。"""
    import json
    from npux.dynamic.manifest import load_manifest, save_manifest

    out_dir = str(tmp_path / "dyn_alias")
    graph, w, b = _tiny_graph()
    build_dynamic_graph(graph, out_dir, log=lambda s: None)
    m = load_manifest(os.path.join(out_dir, "manifest.json"))
    seg = m["segments"][0]
    for wt in seg["weights"]:
        wt["input"] = wt["name"]
        wt["name"] = f"tiny/{wt['name']}"
    for inp in seg["inputs"]:
        inp.pop("shape", None)
    alias_path = os.path.join(out_dir, "manifest_alias.json")
    save_manifest(m, alias_path)

    rt = DynamicModelRuntime(alias_path, log=lambda s: None)
    try:
        x = np.array([[0.2, -0.7, 1.1, 0.4]], dtype=np.float32)
        res = rt.run(x=x)
        ref = x @ w.astype(np.float16).astype(np.float32) + b.astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(res["out"], ref, atol=2e-2, rtol=2e-2)
        np.testing.assert_array_equal(rt.weight_view("tiny/w"), w.astype(np.float16))
        assert rt.weight_view("tiny/b").shape == (3,)
    finally:
        rt.close()


def test_dynamic_runtime_weight_values_without_pool_file(tmp_path):
    out_dir = str(tmp_path / "dyn2")
    graph, w, b = _tiny_graph()
    build_dynamic_graph(graph, out_dir, log=lambda s: None)
    rt = DynamicModelRuntime(
        os.path.join(out_dir, "manifest.json"),
        log=lambda s: None,
        pool_file=os.path.join(str(tmp_path), "no_such_pool.bin"),
        weight_values={"w": w, "b": b},
    )
    try:
        x = np.ones((1, 4), dtype=np.float32)
        res = rt.run(x)
        ref = x @ w.astype(np.float16).astype(np.float32) + b.astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(res["out"], ref, atol=2e-2, rtol=2e-2)
    finally:
        rt.close()