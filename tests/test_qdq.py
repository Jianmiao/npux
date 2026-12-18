"""NPU 端 int8 QDQ 权重图：MatMul int8 权重进动态池 + DequantizeLinear 反量化。"""
import numpy as np

from npux.dynamic.qdq import export_qdq_pack, quantize_graph_qdq
from npux.dynamic.segment_graph import run_pack
from npux.ir import GraphBuilder


def _matmul_graph(seed=0):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((32, 64)) * 0.3).astype(np.float32)
    gb = GraphBuilder("qdq_mm")
    gb.add_input("x", (1, 32), "float32")
    gb.add_weight("w", w)
    gb.add_op("MatMul", ["x", "w"], ["y"], name="mm")
    gb.set_shape("y", (1, 64), "float32")
    gb.add_output("y", (1, 64), "float32")
    return gb.build(), w


def _cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_quantize_graph_qdq_rewires_and_keeps_stats():
    g, w = _matmul_graph()
    qg, stats = quantize_graph_qdq(g, min_numel=128)
    assert stats["quantized"] == 1 and stats["names"] == ["w"]
    assert stats["worst_rel"] < 0.01
    assert stats["granularity"] == "per_channel"
    assert stats["ratio"] < 0.30
    assert qg.weights["w"].dtype == np.int8
    assert "w__scale" in qg.weights and qg.weights["w__scale"].shape == (64,)
    dq = [op for op in qg.ops if op.type == "DequantizeLinear"]
    assert len(dq) == 1 and dq[0].inputs[0] == "w" and dq[0].outputs == ["w__dq"]
    assert dq[0].attrs.get("axis") == 1
    mm = [op for op in qg.ops if op.type == "MatMul"][0]
    assert mm.inputs == ["x", "w__dq"]
    # 原图不被修改
    assert g.weights["w"].dtype == np.float32
    assert all(op.type != "DequantizeLinear" for op in g.ops)


def test_export_qdq_pack_npu_and_cpu_exec(tmp_path):
    g, w = _matmul_graph(seed=3)
    pack = export_qdq_pack(
        g, str(tmp_path / "qdq_pack"), name="qdq_mm", weight_dtype="float16",
        min_numel=128, log=lambda s: None,
    )
    pack.validate()
    entries = {t["name"]: t for t in pack.tensors()}
    assert entries["w"]["dtype"] == "int8"
    assert entries["w"]["nbytes"] == 32 * 64
    assert "scale_offset" not in entries["w"]  # QDQ 图用 DequantizeLinear 节点里的 scale
    assert pack.data["metadata"]["num_int8_weights"] == 1
    assert pack.data["metadata"]["qdq"]["quantized"] == 1

    x = np.random.default_rng(5).standard_normal((1, 32)).astype(np.float32)
    ref = x @ w
    out_cpu, _ = run_pack(pack, {"x": x}, plan="cpu", log=lambda s: None)
    assert _cos(out_cpu["y"], ref) > 0.9999
    out_npu, st = run_pack(pack, {"x": x}, plan="npu", log=lambda s: None)
    assert st["record"][0]["device"] == "npu"
    assert _cos(out_npu["y"], ref) > 0.9999
    # NPU 与 CPU QDQ 结果一致（验证 NPU QDQ 路径本身没算错）
    assert _cos(out_npu["y"], out_cpu["y"]) > 0.99999

def test_per_channel_beats_per_tensor_on_uneven_columns(tmp_path):
    """列幅值差 1000× 的 MatMul 权重：per-channel 应显著优于 per-tensor。"""
    rng = np.random.default_rng(11)
    w = (rng.standard_normal((32, 64)) * 0.3).astype(np.float32)
    col_scale = np.logspace(-1.5, 1.5, 64).astype(np.float32)
    w = w * col_scale[None, :]
    gb = GraphBuilder("qdq_uneven")
    gb.add_input("x", (1, 32), "float32")
    gb.add_weight("w", w)
    gb.add_op("MatMul", ["x", "w"], ["y"], name="mm")
    gb.set_shape("y", (1, 64), "float32")
    gb.add_output("y", (1, 64), "float32")
    g = gb.build()
    x = rng.standard_normal((1, 32)).astype(np.float32)
    ref = x @ w
    outs = {}
    for tag, pc in (("per_channel", True), ("per_tensor", False)):
        p = export_qdq_pack(
            g, str(tmp_path / tag), name="uneven", weight_dtype="float16",
            min_numel=128, per_channel=pc, log=lambda _s: None,
        )
        out, _ = run_pack(p, {"x": x}, plan="cpu", log=lambda _s: None)
        outs[tag] = out["y"]
    assert _cos(outs["per_channel"], ref) > 0.999
    # 小列在 per-tensor 下被整列量成 0，逐元素相对误差能区分两种粒度
    rel_pc = np.mean(np.abs(outs["per_channel"] - ref) / (np.abs(ref) + 1e-3))
    rel_pt = np.mean(np.abs(outs["per_tensor"] - ref) / (np.abs(ref) + 1e-3))
    assert rel_pc < 0.02 and rel_pt > 0.05 and rel_pc < rel_pt / 3
    # NPU 上 per-channel QDQ 同样可执行
    p = export_qdq_pack(
        g, str(tmp_path / "pc_npu"), name="uneven", weight_dtype="float16",
        min_numel=128, per_channel=True, log=lambda _s: None,
    )
    out_npu, st = run_pack(p, {"x": x}, plan="npu", log=lambda _s: None)
    assert st["record"][0]["device"] == "npu"
    assert _cos(out_npu["y"], outs["per_channel"]) > 0.9999