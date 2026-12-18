"""WeightPack 存储精度：bfloat16 / int8（per-channel scale）打包与反量化回放。"""
import numpy as np
import pytest

from npux.dynamic.ir_executor import IRSegmentExecutor
from npux.dynamic.multi_export import build_segment_pack
from npux.dynamic.weight_codec import bf16_u16_to_f32, decode_bf16, encode_bf16, f32_to_bf16_u16


def _cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_bf16_encode_decode_error_bound():
    r = np.random.default_rng(1)
    a = (r.standard_normal((64, 128)) * 0.3).astype(np.float32)
    raw = encode_bf16(a)
    assert len(raw) == a.size * 2
    back = decode_bf16(raw, a.shape)
    assert back.dtype == np.float32 and back.shape == a.shape
    rel = float(np.abs(back - a).max() / np.abs(a).max())
    assert rel < 0.01, rel
    # 位模式往返稳定
    again = bf16_u16_to_f32(f32_to_bf16_u16(back))
    assert np.array_equal(again, back)


@pytest.fixture()
def tiny_pack(tmp_path):
    from npux.ir import GraphBuilder

    rng = np.random.default_rng(5)
    w = (rng.standard_normal((32, 64)) * 0.3).astype(np.float32)
    b = (rng.standard_normal(64) * 0.05).astype(np.float32)
    gb = GraphBuilder("tiny")
    gb.add_input("x", (1, 32), "float32")
    gb.add_weight("w", w)
    gb.add_weight("b", b)
    gb.add_op("MatMul", ["x", "w"], ["mm"], name="mm")
    gb.set_shape("mm", (1, 64), "float32")
    gb.add_op("Add", ["mm", "b"], ["y"], name="add")
    gb.set_shape("y", (1, 64), "float32")
    gb.add_output("y", (1, 64), "float32")
    pack = build_segment_pack(
        [{"graph": gb.build(), "name": "seg"}], str(tmp_path / "src"),
        weight_dtype="float32", log=lambda s: None,
    )
    return pack, w, b, tmp_path


def _run(pack, x):
    ex = IRSegmentExecutor(pack, device="cpu")
    try:
        seg = pack.segments[0]
        return ex.run_segment(seg, {"x": x})["y"]
    finally:
        ex.close()


def test_repack_bfloat16_roundtrip_and_cpu_exec(tiny_pack):
    pack, w, b, tmp_path = tiny_pack
    x = np.random.default_rng(2).standard_normal((1, 32)).astype(np.float32)
    ref = _run(pack, x)

    out = pack.repack(str(tmp_path / "bf16"), weight_dtype="bfloat16", log=lambda s: None)
    out.validate()
    assert out.weight_dtype == "bfloat16"
    # 权重大小约为 f32 的一半（+256B 对齐）
    assert out.pool_bytes < pack.pool_bytes * 0.65, (out.pool_bytes, pack.pool_bytes)
    entries = {t["name"]: t for t in out.tensors()}
    assert all(t["dtype"] == "bfloat16" for t in entries.values())
    for key, src in (("seg::w", w), ("seg::b", b)):
        got = out.read_weight(key)
        assert got.shape == src.shape
        assert float(np.abs(got - src).max() / np.abs(src).max()) < 0.01
    y = _run(out, x)
    assert _cos(y, ref) > 0.9999, _cos(y, ref)


def test_repack_int8_quantizes_2d_keeps_1d_and_exec(tiny_pack):
    pack, w, b, tmp_path = tiny_pack
    x = np.random.default_rng(4).standard_normal((1, 32)).astype(np.float32)
    ref = _run(pack, x)

    out = pack.repack(str(tmp_path / "int8"), weight_dtype="int8", min_numel=32, log=lambda s: None)
    out.validate()
    assert out.weight_dtype == "int8"
    entries = {t["name"]: t for t in out.tensors()}
    assert entries["seg::w"]["dtype"] == "int8"
    assert "scale_offset" in entries["seg::w"]
    assert entries["seg::w"]["scale_shape"] == [32, 1]
    assert entries["seg::b"]["dtype"] == "float32"  # 1D bias 不量化
    assert "scale_offset" not in entries["seg::b"]
    assert out.pool_bytes < pack.pool_bytes

    w_back = out.read_weight("seg::w")
    rel = float(np.abs(w_back - w).max() / np.abs(w).max())
    assert rel < 5e-3, rel
    assert np.array_equal(out.read_weight("seg::b"), b)
    y = _run(out, x)
    assert _cos(y, ref) > 0.9999, _cos(y, ref)


def test_repack_errors(tiny_pack):
    pack, _w, _b, tmp_path = tiny_pack
    with pytest.raises(Exception):
        pack.repack(pack.base_dir, weight_dtype="float16")
    with pytest.raises(Exception):
        pack.repack(str(tmp_path / "bad"), weight_dtype="int4")