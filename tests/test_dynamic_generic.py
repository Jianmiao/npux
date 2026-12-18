"""通用动态权重后端回归测试（方案 2 通用化）。"""

from __future__ import annotations

import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from npux.dynamic import DynamicModelRuntime, build_dynamic_onnx
from npux.dynamic.manifest import ALIGN


def _tiny_onnx(path):
    rng = np.random.default_rng(7)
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
        nodes, "tiny",
        [x], [out, out2],
        initializer=[
            numpy_helper.from_array(w, "w"),
            numpy_helper.from_array(b, "b"),
        ],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return w, b


def test_dynamic_onnx_tiny_multiaoutput_and_pool_update(tmp_path):
    model_path = str(tmp_path / "tiny.onnx")
    out_dir = str(tmp_path / "dyn")
    w, b = _tiny_onnx(model_path)
    manifest = build_dynamic_onnx(model_path, out_dir, log=lambda s: None)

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
        # 池内权重视图：零拷贝指向 pool_offset，内容与原始 f16 权重逐元素相等。
        wv = rt.weight_view("w")
        assert wv.shape == (4, 3)
        assert wv.ctypes.data == rt.pool_address + next(
            x["offset"] for x in seg["weights"] if x["name"] == "w")
        np.testing.assert_array_equal(wv, w.astype(np.float16))

        # 热替换池里的原始权重，不重建图；证明图确实读的是池内偏移。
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

    model_path = str(tmp_path / "tiny_alias.onnx")
    out_dir = str(tmp_path / "dyn_alias")
    w, b = _tiny_onnx(model_path)
    build_dynamic_onnx(model_path, out_dir, log=lambda s: None)
    m = load_manifest(os.path.join(out_dir, "manifest.json"))
    seg = m["segments"][0]
    for wt in seg["weights"]:
        wt["input"] = wt["name"]
        wt["name"] = f"tiny/{wt['name']}"
    for inp in seg["inputs"]:
        inp.pop("shape", None)  # legacy 适配 manifest 不记录激活 shape
    alias_path = os.path.join(out_dir, "manifest_alias.json")
    save_manifest(m, alias_path)

    rt = DynamicModelRuntime(alias_path, log=lambda s: None)
    try:
        x = np.array([[0.2, -0.7, 1.1, 0.4]], dtype=np.float32)
        res = rt.run(x=x)
        ref = x @ w.astype(np.float16).astype(np.float32) + b.astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(res["out"], ref, atol=2e-2, rtol=2e-2)
        np.testing.assert_array_equal(rt.weight_view("tiny/w"), w.astype(np.float16))
        # 段内限定名也能查到（与 SDXL 池 <segment>/<local> 命名同构）
        assert rt.weight_view("tiny/b").shape == (3,)
    finally:
        rt.close()


def test_dynamic_runtime_weight_values_without_pool_file(tmp_path):
    model_path = str(tmp_path / "tiny2.onnx")
    out_dir = str(tmp_path / "dyn2")
    w, b = _tiny_onnx(model_path)
    build_dynamic_onnx(model_path, out_dir, log=lambda s: None)
    # 显式指向一个不存在的池文件，仅靠 weight_values 填充整个池。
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