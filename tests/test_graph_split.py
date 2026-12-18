"""split_graph：按拓扑序号把自研 IR 图切成两段并打包执行。"""
import numpy as np
import pytest

from npux.dynamic.graph_split import split_graph
from npux.dynamic.multi_export import build_segment_pack
from npux.dynamic.segment_graph import run_pack
from npux.ir import GraphBuilder


def _two_layer_graph():
    rng = np.random.default_rng(7)
    w1 = (rng.standard_normal((4, 6)) * 0.2).astype(np.float32)
    b1 = (rng.standard_normal(6) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((6, 3)) * 0.2).astype(np.float32)
    b2 = (rng.standard_normal(3) * 0.05).astype(np.float32)
    gb = GraphBuilder("two_layer")
    gb.add_input("x", (1, 4), "float32")
    gb.add_weight("w1", w1)
    gb.add_weight("b1", b1)
    gb.add_weight("w2", w2)
    gb.add_weight("b2", b2)
    gb.add_op("MatMul", ["x", "w1"], ["mm1"], name="mm1")
    gb.set_shape("mm1", (1, 6), "float32")
    gb.add_op("Add", ["mm1", "b1"], ["h"], name="add1")
    gb.set_shape("h", (1, 6), "float32")
    gb.add_op("Relu", ["h"], ["act"], name="relu")
    gb.set_shape("act", (1, 6), "float32")
    gb.add_op("MatMul", ["act", "w2"], ["mm2"], name="mm2")
    gb.set_shape("mm2", (1, 3), "float32")
    gb.add_op("Add", ["mm2", "b2"], ["y"], name="add2")
    gb.set_shape("y", (1, 3), "float32")
    gb.add_output("y", (1, 3), "float32")
    return gb.build(), (w1, b1, w2, b2)


def test_split_graph_crossings_and_weights():
    g, _ = _two_layer_graph()
    left, right = split_graph(g, 3)  # 切在 Relu（第 3 个算子）后面：left 前 3 个 op
    assert [op.name for op in left.ops] == ["mm1", "add1", "relu"]
    assert [op.name for op in right.ops] == ["mm2", "add2"]
    assert [t.name for t in left.outputs] == ["act"]
    assert [t.name for t in right.inputs] == ["act"]
    assert set(left.weights) == {"w1", "b1"}
    assert set(right.weights) == {"w2", "b2"}
    assert [t.name for t in left.inputs] == ["x"]
    assert [t.name for t in right.outputs] == ["y"]


def test_split_graph_bad_index():
    g, _ = _two_layer_graph()
    for k in (0, len(g.ops), 99):
        with pytest.raises(ValueError):
            split_graph(g, k)


def test_split_graph_pack_matches_reference(tmp_path):
    g, (w1, b1, w2, b2) = _two_layer_graph()
    left, right = split_graph(g, 3, name_left="a", name_right="b")
    pack = build_segment_pack(
        [{"graph": left, "name": "a"}, {"graph": right, "name": "b"}],
        str(tmp_path / "split_pack"), weight_dtype="float32", log=lambda s: None,
    )
    x = np.random.default_rng(1).standard_normal((1, 4)).astype(np.float32)
    out, stats = run_pack(pack, {"x": x}, plan="cpu", log=lambda s: None)
    ref = (np.maximum(x @ w1 + b1, 0) @ w2 + b2).astype(np.float32)
    assert np.allclose(out["y"], ref, atol=1e-6)
    assert [r["segment"] for r in stats["record"]] == ["a", "b"]
    assert stats["record"][0]["device"] == "cpu"