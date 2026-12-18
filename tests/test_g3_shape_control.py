"""G3：Swin-T shape 链折叠、动态 batch/seq 分桶、控制流显式拒绝 + CPU 回退。"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from npux.backends.cpu import CpuCompiled
from npux.capability import resolve as cap_resolve
from npux.frontend.control_flow import ControlFlowFallbackRuntime, detect_control_flow, fallback_plan
from npux.frontend.ir_export import export_ir
from npux.frontend.onnx_dynamic import OnnxBucketRuntime
from npux.frontend.onnx_frontend import ControlFlowNotSupportedError, OnnxFrontend


def _write(model, tmp_path, name):
    p = tmp_path / name
    onnx.save(model, str(p))
    return str(p)


def _if_model():
    c1 = numpy_helper.from_array(np.ones(1, np.float32), "c1")
    then_g = helper.make_graph(
        [helper.make_node("Add", ["x", "c1"], ["y"])], "then", [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])], [c1])
    else_g = helper.make_graph(
        [helper.make_node("Sub", ["x", "c1"], ["y"])], "else", [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])], [c1])
    node = helper.make_node("If", ["cond"], ["y"], then_branch=then_g, else_branch=else_g)
    g = helper.make_graph(
        [node], "if_graph",
        [helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
         helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    return m


def _loop_model():
    body = helper.make_graph(
        [helper.make_node("Identity", ["cond_in"], ["cond_out"]),
         helper.make_node("Identity", ["x_in"], ["x_out"])],
        "body",
        [helper.make_tensor_value_info("iter", TensorProto.INT64, []),
         helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
         helper.make_tensor_value_info("x_in", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
         helper.make_tensor_value_info("x_out", TensorProto.FLOAT, [2])])
    node = helper.make_node("Loop", ["M", "cond", "x0"], ["y"], body=body)
    g = helper.make_graph(
        [node], "loop_graph",
        [helper.make_tensor_value_info("M", TensorProto.INT64, []),
         helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
         helper.make_tensor_value_info("x0", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    return m


def test_swin_shape_chain_folded_and_matches_reference():
    path = "bench/artifacts/wild/swin_t.onnx"
    g = OnnxFrontend().load(path, fold=True)
    assert [(t.name, t.shape) for t in g.outputs] == [("output", (1, 1000))]
    assert g.meta["folded_ops"] > 2500
    assert len(g.ops) < 1000
    bad = [k for k, v in g.shapes.items() if v and any((not isinstance(d, int)) or d <= 0 for d in v)]
    assert not bad, bad[:5]
    # 原先残留的 shape 链节点必须已全部折成常量权重或彻底移除
    names = {op.name for op in g.ops}
    assert "/features/features.1/features.1.0/attn/Concat_5" not in names
    for op in g.ops:
        if op.type == "Reshape":
            assert op.inputs[1] in g.weights, op.name

    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
    out = CpuCompiled(g, g.shapes).run({"input": x})["output"]
    ref = ReferenceEvaluator(onnx.load(path)).run(None, {"input": x})[0]
    assert out.shape == ref.shape == (1, 1000)
    assert np.isfinite(out).all()
    assert float(np.max(np.abs(out - ref))) < 1e-4


def test_dynamic_batch_bucketing():
    path = "bench/probe_models/dyn_batch.onnx"
    g = OnnxFrontend().load(path, input_shapes={"x": (4, 16)}, symbols={"b": 4})
    assert g.inputs[0].shape == (4, 16) and g.outputs[0].shape == (4, 16)
    # 不固化时给出明确 bucketing 提示
    try:
        OnnxFrontend().load(path)
        raise AssertionError("动态输入应被拒绝")
    except ValueError as e:
        assert "input_shapes" in str(e) and "OnnxBucketRuntime" in str(e)

    rt = OnnxBucketRuntime(path, buckets=[1, 2, 4])
    x = np.random.default_rng(1).standard_normal((3, 16)).astype(np.float32)
    out = rt.run({"x": x})["o"]
    ref = ReferenceEvaluator(onnx.load(path)).run(None, {"x": x})[0]
    assert out.shape == (3, 16)
    assert np.max(np.abs(out - ref)) == 0.0
    assert rt.last_record["buckets"] == {"b": 4}
    rt.run({"x": x})
    assert rt.stats["compiles"] == 1 and rt.stats["runs"] == 2
    try:
        rt.run({"x": np.zeros((5, 16), np.float32)})
        raise AssertionError("超过最大桶应报错")
    except ValueError as e:
        assert "超过最大桶" in str(e)


def test_dynamic_seq_bucketing():
    path = "bench/artifacts/dynamic_probe/addone_dyn.onnx"
    rt = OnnxBucketRuntime(path, buckets={"seq": [4, 8]})
    for seq, want_bucket in ((5, 8), (3, 4), (5, 8)):
        x = np.random.default_rng(seq).standard_normal((1, seq, 64)).astype(np.float32)
        out = rt.run({"x": x})["y"]
        ref = ReferenceEvaluator(onnx.load(path)).run(None, {"x": x})[0]
        assert out.shape == (1, seq, 64)
        assert float(np.max(np.abs(out - ref))) < 1e-5
        assert rt.last_record["buckets"] == {"seq": want_bucket}
    assert rt.stats["compiles"] == 2 and rt.stats["runs"] == 3
    try:
        rt.run({"x": np.zeros((1, 9, 64), np.float32)})
        raise AssertionError("seq=9 超过最大桶 8 应报错")
    except ValueError as e:
        assert "seq=9" in str(e) and "超过最大桶" in str(e)


def test_control_flow_explicit_reject_and_fallback(tmp_path):
    if_path = _write(_if_model(), tmp_path, "if.onnx")
    loop_path = _write(_loop_model(), tmp_path, "loop.onnx")
    assert [o["op_type"] for o in detect_control_flow(if_path)] == ["If"]
    assert [o["op_type"] for o in detect_control_flow(loop_path)] == ["Loop"]

    g = OnnxFrontend().load(if_path)
    cf = g.meta["control_flow"]
    assert cf["compile"] == "rejected"
    assert cf["fallback"]["device"] == "cpu" and "ReferenceEvaluator" in cf["fallback"]["executor"]
    try:
        export_ir(g)
        raise AssertionError("控制流静态编译应显式拒绝")
    except ControlFlowNotSupportedError as e:
        assert "控制流" in str(e) and "If" in str(e)
    try:
        CpuCompiled(g, g.shapes)
        raise AssertionError("CPU 自研执行器也应显式拒绝控制流")
    except ControlFlowNotSupportedError:
        pass

    rt = ControlFlowFallbackRuntime(if_path)
    plan = rt.plan
    assert plan["has_control_flow"] and plan["npu_compile"] == "rejected"
    assert plan["strategy"] == "explicit_reject_static_compile+split_control_flow_segment_to_cpu"
    assert plan["fallback"]["device"] == "cpu"
    assert plan["fallback"]["op_types"] == ["If"]
    x = np.arange(4, dtype=np.float32).reshape(2, 2)
    out_t = rt.run({"cond": np.array(True), "x": x})["y"]
    out_f = rt.run({"cond": np.array(False), "x": x})["y"]
    ref_t = ReferenceEvaluator(onnx.load(if_path)).run(None, {"cond": np.array(True), "x": x})[0]
    ref_f = ReferenceEvaluator(onnx.load(if_path)).run(None, {"cond": np.array(False), "x": x})[0]
    assert np.array_equal(out_t, ref_t) and np.array_equal(out_f, ref_f)
    assert rt.stats["fallbacks"] == 2
    rec = rt.stats["last_record"]
    assert rec["fallback_from"] == "npux_static_compile"
    assert rec["fallback_to"] == "onnx.reference.ReferenceEvaluator"
    assert rec["fallback_reason"] == "control_flow:If"

    # Loop 同样显式拒绝 + 回退执行
    rt_loop = ControlFlowFallbackRuntime(loop_path)
    out = rt_loop.run({"M": np.array(2, np.int64), "cond": np.array(True),
                       "x0": np.array([1.5, -2.0], np.float32)})["y"]
    assert np.allclose(out, [1.5, -2.0])
    assert rt_loop.stats["fallback_reason"] == "control_flow:Loop"
    assert cap_resolve("If")[0] == "REJECT" and cap_resolve("Loop")[0] == "REJECT"
    assert cap_resolve("Scan")[0] == "REJECT"