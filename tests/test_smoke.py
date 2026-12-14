"""S0 冒烟测试：确认骨架可用、现有核心链路未被破坏。

不依赖 NPU 硬件也能跑（涉硬件的用例会自动 skip）。
"""

import numpy as np
import pytest


def test_import_core():
    import npuforge

    assert hasattr(npuforge, "Compiler")
    assert hasattr(npuforge, "Runtime")
    assert hasattr(npuforge, "TensorSpec")
    assert npuforge.__version__


def test_ir_build():
    from npuforge.ir import GraphBuilder

    b = GraphBuilder("tiny")
    x = b.add_input("x", (2, 4))
    b.add_op("Relu", ["x"], ["h"])
    b.add_output("h", (2, 4))
    g = b.build()

    assert len(g) == 1
    assert g.inputs[0].name == "x"
    assert g.outputs[0].name == "h"
    assert g.inputs[0].nbytes == 2 * 4 * 2


def test_cpu_exec_matmul():
    """2 层 MLP，numpy 执行器 vs 手算，必须逐位一致。"""
    from npuforge.backends.cpu import CpuBackend
    from npuforge.ir import GraphBuilder

    rng = np.random.default_rng(0)
    W1 = (rng.standard_normal((8, 16)) * 0.1).astype(np.float32)
    W2 = (rng.standard_normal((16, 4)) * 0.1).astype(np.float32)
    x = rng.standard_normal((3, 8)).astype(np.float32)

    b = GraphBuilder("mlp")
    b.add_input("x", (3, 8), "float32")
    b.add_weight("W1", W1)
    b.add_weight("W2", W2)
    b.add_op("MatMul", ["x", "W1"], ["h1"])
    b.add_op("Relu", ["h1"], ["a1"])
    b.add_op("MatMul", ["a1", "W2"], ["y"])
    b.add_output("y", (3, 4), "float32")
    g = b.build()

    out = CpuBackend().compile(g, {}).run({"x": x})["y"]
    ref = np.maximum(x @ W1, 0.0) @ W2
    # 执行器可能走 torch 的 GEMM，与 numpy 的 BLAS 在 float32 下不会逐位相同
    assert np.allclose(out, ref, rtol=1e-5, atol=1e-6), \
        f"max_abs_err={np.abs(out - ref).max():.3e}"


def test_shape_slice_negative_extreme():
    """Swin 用 -9223372036854775807 表示反向走到头，shape 不能溢出成 2^63。"""
    from npuforge.frontend.shapes import propagate
    from npuforge.ir import Op

    shapes = {"x": (5, 2)}
    weights = {
        "st": np.array([-1], np.int64),
        "en": np.array([-9223372036854775807], np.int64),
        "ax": np.array([0], np.int64),
        "sp": np.array([-1], np.int64),
    }
    op = Op(type="Slice", name="slice", inputs=["x", "st", "en", "ax", "sp"],
            outputs=["y"])
    assert propagate([op], shapes, weights) == 1
    assert shapes["y"] == (5, 2)


def test_partition_greedy():
    from npuforge.backends.cpu import CpuBackend
    from npuforge.ir import GraphBuilder
    from npuforge.schedule import partition

    b = GraphBuilder("p")
    b.add_input("x", (4, 4))
    b.add_op("Relu", ["x"], ["h1"])
    b.add_op("Add", ["h1", "h1"], ["h2"])
    b.add_op("Softmax", ["h2"], ["y"])
    b.add_output("y", (4, 4))
    g = b.build()

    plan = partition(g, [CpuBackend()])
    assert len(plan.segments) == 1
    assert plan.segments[0].backend == "cpu"
    assert len(plan.segments[0].ops) == 3


def test_engine_coverage():
    from npuforge.engine import Engine
    from npuforge.ir import GraphBuilder

    b = GraphBuilder("cov")
    b.add_input("x", (4, 4))
    b.add_op("Relu", ["x"], ["h"])
    b.add_op("FakeOpNotInAnyBackend", ["h"], ["y"])
    b.add_output("y", (4, 4))

    cov = Engine(enable=("cpu",)).coverage(b.build())
    assert cov["total_ops"] == 2
    assert cov["union_ratio"] == 0.5
    assert "FakeOpNotInAnyBackend" in cov["unsupported"]


def test_backends_reported():
    from npuforge.engine import Engine

    rows = Engine().backends()
    names = [n for n, _ in rows]
    assert "cpu" in names
    assert dict(rows)["cpu"] is True


def test_onnx_int64_input_downcast_to_i32(tmp_path):
    """int64 图输入必须在边界对象上也降成 i32。

    只改 dtypes 表不够：IR 导出照 Tensor.dtype 写端口，i64 端口会被 VCL 降成
    f16，Gather 索引直接坏掉（GPT-2 的 input_ids 踩过，cos 只有 0.54）。
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from npuforge.frontend.ir_export import export_ir
    from npuforge.frontend.onnx_frontend import OnnxFrontend

    inp = helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 4])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 3])
    table = numpy_helper.from_array(np.arange(30, dtype=np.float32).reshape(10, 3), "table")
    node = helper.make_node("Gather", ["ids", "table"], ["y"], axis=0)
    graph = helper.make_graph([node], "g", [inp], [out], [table])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    path = tmp_path / "gather_i64.onnx"
    onnx.save(model, path)

    g = OnnxFrontend().load(str(path))
    assert g.inputs[0].dtype == "int32"
    assert g.dtypes["ids"] == "int32"
    xml, _ = export_ir(g)
    text = xml.decode() if isinstance(xml, (bytes, bytearray)) else xml
    assert 'element_type="i32"' in text
    assert 'element_type="i64"' not in text



@pytest.mark.skipif(
    not __import__("os").path.exists(r"E:\Intel NPU推理后端自建\probe\mlp.blob"),
    reason="缺少 probe/mlp.blob",
)
def test_npu_blob_loads():
    """NPU 侧最小可用性：能加载已编译 blob 并探测到参数。"""
    import npuforge as nf

    rt = nf.Runtime()
    blob = open(r"E:\Intel NPU推理后端自建\probe\mlp.blob", "rb").read()
    g = rt.load(blob)
    try:
        assert len(g.args) == 2
        assert g.inputs[0].shape == (1, 64, 512)
    finally:
        g.close()
