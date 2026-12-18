"""注意力 softmax 算后除 IR pass 测试（长 key 改写，短 key 不变）。"""
import os

import numpy as np

from npux.backends.cpu import CpuCompiled
from npux.dynamic.exporter import build_dynamic_graph
from npux.dynamic.segment_graph import run_pack
from npux.dynamic.weightpack import build_weightpack
from npux.ir import GraphBuilder
from npux.ir.softmax_div import rewrite_softmax_matmul


def _cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _graph(shape, d=32, seed=0, v_weight=True, v=None):
    rng = np.random.default_rng(seed)
    sshape = tuple(shape)
    key_len = sshape[-1]
    gb = GraphBuilder("attn")
    gb.add_input("s", sshape, "float32")
    if v is None:
        v = (rng.standard_normal((key_len, d)) * 0.2).astype(np.float32)
    if v_weight:
        gb.add_weight("V", v)
    else:
        gb.add_input("V", v.shape, "float32")
    gb.add_op("Softmax", ["s"], ["p"], name="sm", axis=-1)
    gb.set_shape("p", sshape, "float32")
    gb.add_op("MatMul", ["p", "V"], ["y"], name="mm")
    gb.set_shape("y", sshape[:-1] + (d,), "float32")
    gb.add_output("y", sshape[:-1] + (d,), "float32")
    return gb.build(), v


def test_long_key_rewritten_and_matches_softmax_matmul():
    g, _ = _graph((2, 4, 600), d=16, seed=1)
    g2, stats = rewrite_softmax_matmul(g, min_key_len=512)
    assert stats["rewritten"] == 1 and stats["skipped"] == 0
    assert stats["details"][0]["key_len"] == 600 and stats["details"][0]["axis"] == 2
    types = [op.type for op in g2.ops]
    assert "Softmax" not in types
    assert {"ReduceMax", "Sub", "Exp", "ReduceSum", "MatMul", "Div"} <= set(types)
    # 原图不动
    assert any(op.type == "Softmax" for op in g.ops)

    s = np.random.default_rng(2).standard_normal((2, 4, 600)).astype(np.float32)
    ref = CpuCompiled(g, g.shapes).run({"s": s})["y"]
    out = CpuCompiled(g2, g2.shapes).run({"s": s})["y"]
    assert out.shape == ref.shape and np.all(np.isfinite(out))
    assert np.max(np.abs(out - ref)) < 1e-4
    assert _cos(out, ref) > 0.999999


def test_short_key_kept_as_fused_softmax():
    g, _ = _graph((2, 4, 64), d=16, seed=3)
    g2, stats = rewrite_softmax_matmul(g, min_key_len=512)
    assert stats["rewritten"] == 0 and stats["skipped"] == 1
    assert [op.type for op in g2.ops] == ["Softmax", "MatMul"]


def test_non_matmul_consumer_skipped():
    g, _ = _graph((1, 2, 600), d=8, seed=4)
    # 加一个 Softmax 输出的第二个消费者（Relu）→ 不应改写
    from npux.ir import Op

    ops = list(g.ops)
    ops.append(Op("Relu", "relu", ["p"], ["r"], {}))
    g.ops = ops
    g.shapes["r"] = g.shapes["p"]
    g.dtypes["r"] = "float32"
    g2, stats = rewrite_softmax_matmul(g, min_key_len=512)
    assert stats["rewritten"] == 0 and stats["skipped"] == 1
    assert any(op.type == "Softmax" for op in g2.ops)


def test_rewritten_graph_runs_on_real_npu(tmp_path):
    g, v = _graph((1, 1, 4, 600), d=32, seed=5, v_weight=True)
    out_dir = str(tmp_path / "smdiv")
    manifest = build_dynamic_graph(
        g, out_dir, name="smdiv", weight_dtype="float16", min_weight_elems=64,
        softmax_div_min_key=512, log=lambda _s: None,
    )
    assert manifest["metadata"]["softmax_div"]["rewritten"] == 1
    pack = build_weightpack(
        os.path.join(out_dir, "manifest.json"), out_dir, name="smdiv",
        architecture="attention_test",
    )
    s = np.random.default_rng(6).standard_normal((1, 1, 4, 600)).astype(np.float32)
    ref = CpuCompiled(g, g.shapes).run({"s": s})["y"]
    yc, _ = run_pack(pack, {"s": s}, plan="cpu", log=lambda _s: None)
    yn, st = run_pack(pack, {"s": s}, plan="npu", log=lambda _s: None)
    assert st["record"][0]["device"] == "npu"
    assert np.all(np.isfinite(yn["y"]))
    assert _cos(yn["y"], ref) > 0.999
    assert _cos(yn["y"], yc["y"]) > 0.999