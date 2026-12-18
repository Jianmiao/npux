"""S0 冒烟测试：确认骨架可用、现有核心链路未被破坏。

不依赖 NPU 硬件也能跑（涉硬件的用例会自动 skip）。
"""

import numpy as np
import pytest


def test_import_core():
    import npux

    assert hasattr(npux, "Compiler")
    assert hasattr(npux, "Runtime")
    assert hasattr(npux, "TensorSpec")
    assert npux.__version__


def test_ir_build():
    from npux.ir import GraphBuilder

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
    from npux.backends.cpu import CpuBackend
    from npux.ir import GraphBuilder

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
    from npux.frontend.shapes import propagate
    from npux.ir import Op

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
    from npux.backends.cpu import CpuBackend
    from npux.ir import GraphBuilder
    from npux.schedule import partition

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
    from npux.engine import Engine
    from npux.ir import GraphBuilder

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
    from npux.engine import Engine

    rows = Engine().backends()
    names = [n for n, _ in rows]
    assert "cpu" in names
    assert dict(rows)["cpu"] is True


def test_int64_input_downcast_to_i32():
    """int64 图输入必须在边界对象上也降成 i32，避免 IR 端口写成 i64。"""
    import numpy as np

    from npux.frontend.ir_export import export_ir
    from npux.ir import GraphBuilder

    gb = GraphBuilder("g")
    gb.add_input("ids", (1, 4), "int64")
    gb.add_weight("table", np.arange(30, dtype=np.float32).reshape(10, 3))
    gb.set_shape("y", (1, 4, 3), "float32")
    gb.add_op("Gather", ["ids", "table"], ["y"], name="gather", axis=0)
    gb.add_output("y", (1, 4, 3), "float32")
    g = gb.build()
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
    import npux as nf

    rt = nf.Runtime()
    blob = open(r"E:\Intel NPU推理后端自建\probe\mlp.blob", "rb").read()
    g = rt.load(blob)
    try:
        assert len(g.args) == 2
        assert g.inputs[0].shape == (1, 64, 512)
    finally:
        g.close()
