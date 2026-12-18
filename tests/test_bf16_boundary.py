"""BF16→FP16 2^k 缩放精度边界接入通用 WeightPack 的测试。"""
import numpy as np

from npux.dynamic.bf16_boundary import (
    DEFAULT_LIMIT,
    inverse_scale_factors,
    round_to_bf16,
    scale_bf16_graph,
    scale_to_f16,
    export_bf16_pack,
)
from npux.dynamic.segment_graph import run_pack
from npux.ir import GraphBuilder


def _cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_scale_to_f16_preserves_bf16_in_range_and_flags_underflow():
    # 1e6 超出 f16 上限，按 2^k 只缩不放压进 limit
    x = np.array([1e6, -3e5, 1e-2, 0.0, 42.5], dtype=np.float32)
    h, s, info = scale_to_f16(x, limit=DEFAULT_LIMIT)
    assert 0 < s < 1 and abs(np.log2(s) - round(np.log2(s))) < 1e-9
    assert np.all(np.isfinite(h)) and float(np.abs(h).max()) <= 65504.0
    assert info["lossless"] and info["flushed"] == 0 and not info["overflow"]
    back = h.astype(np.float32) / np.float32(s)
    assert np.array_equal(back, round_to_bf16(x))  # bf16→f16 逐位无损
    # 极小值会被 f16 规格化下界冲掉，必须如实标为有损
    tiny = np.array([1e-9, 1e-10], dtype=np.float32)
    h2, s2, info2 = scale_to_f16(tiny)
    assert s2 == 1.0 and not info2["lossless"] and info2["flushed"] == 2
    assert np.all(h2 == 0)
    # 反向 1/s 拆成不超过 2^15 的精确因子
    fac = inverse_scale_factors(2.0 ** -19)
    assert all(f <= 2.0 ** 15 and f > 0 for f in fac)
    assert abs(float(np.prod(fac)) - 2.0 ** 19) < 1e-6


def test_scale_bf16_graph_rewires_and_compensates_bias():
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((32, 16)) * 4e4).astype(np.float32)  # 峰值 >> 65504
    w = round_to_bf16(w)
    b = round_to_bf16((rng.standard_normal(16) * 4e4).astype(np.float32))
    gb = GraphBuilder("bf16_gemm")
    gb.add_input("x", (1, 32), "float32")
    gb.add_weight("w", w)
    gb.add_weight("b", b)
    gb.add_op("Gemm", ["x", "w", "b"], ["y"], name="gemm", attrs={"alpha": 1.0, "beta": 1.0, "transB": 0})
    gb.set_shape("y", (1, 16), "float16")
    gb.add_output("y", (1, 16), "float16")
    g = gb.build()
    g2, stats = scale_bf16_graph(g)
    assert stats["num_weights"] == 1 and stats["scaled_weights"] == 1
    assert stats["compensated_ops"] == 1 and stats["inserted_muls"] >= 1
    info = stats["weights"]["w"]
    assert info["scale"] < 1 and info["lossless"] and np.isfinite(info["max_abs"])
    assert [op.type for op in g2.ops] == ["Gemm"] + ["Mul"] * stats["inserted_muls"]
    assert g2.ops[0].outputs[0].endswith("__bs")
    assert g2.ops[-1].outputs == ["y"]
    assert float(np.abs(g2.weights["w"]).max()) <= DEFAULT_LIMIT
    assert float(np.abs(g2.weights["b"]).max()) <= DEFAULT_LIMIT
    # 原图不被修改
    assert float(np.abs(g.weights["w"]).max()) > 65504


def test_export_bf16_pack_cpu_and_npu_match_reference(tmp_path):
    rng = np.random.default_rng(7)
    # 大权重用于触发 2^k 缩放（正常 f16 直接 cast 会变成 inf）
    w = round_to_bf16((rng.standard_normal((32, 64)) * 3e4).astype(np.float32))
    w[0, 0] = np.float32(1.0e6)
    gb = GraphBuilder("bf16_mm")
    gb.add_input("x", (1, 32), "float32")
    gb.add_weight("w", w)
    gb.add_op("MatMul", ["x", "w"], ["y"], name="mm")
    gb.set_shape("y", (1, 64), "float16")
    gb.add_output("y", (1, 64), "float16")
    g = gb.build()

    pack = export_bf16_pack(g, str(tmp_path / "bf16_pack"), name="bf16_mm", log=lambda _s: None)
    pack.validate()
    bd = pack.precision_boundary()
    assert bd is not None and bd["source_dtype"] == "bfloat16"
    assert bd["weights"]["w"]["scale"] < 1.0
    assert bd["scaled_weights"] == 1 and bd["inserted_muls"] >= 1
    assert pack.architecture == "bf16_boundary"
    entries = {t["name"]: t for t in pack.tensors()}
    assert entries["w"]["dtype"] == "float16"
    # 池里的权重不再是 inf/NaN
    w_pool = pack.read_weight("w")
    assert np.all(np.isfinite(w_pool))
    assert float(np.abs(w_pool).max()) <= 65504.0

    x = (rng.standard_normal((1, 32)) * 1e-3).astype(np.float32)
    ref = x.astype(np.float64) @ w.astype(np.float64)
    out_cpu, _ = run_pack(pack, {"x": x}, plan="cpu", log=lambda _s: None)
    assert np.all(np.isfinite(out_cpu["y"]))
    assert _cos(out_cpu["y"], ref) > 0.9999
    out_npu, st = run_pack(pack, {"x": x}, plan="npu", log=lambda _s: None)
    assert st["record"][0]["device"] == "npu"
    assert np.all(np.isfinite(out_npu["y"]))
    assert _cos(out_npu["y"], ref) > 0.9999
    assert _cos(out_npu["y"], out_cpu["y"]) > 0.9999