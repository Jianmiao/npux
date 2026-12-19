"""N00 多目标平台适配：目标表 / 环境覆盖 / 跨代离线编译 / compat 预检。

当前机器只有 NPU3720，但 VCL 编译器内置 3720/4000/5010/5020 多平台后端；
本文件只验证编译层与平台元数据，不要求目标代际实机（运行时另由云实例探针验收）。
"""
import numpy as np
import pytest

from npux import compat, vcl
from npux.backends.npu import NpuBackend
from npux.frontend.ir_export import export_ir
from npux.ir import GraphBuilder
from npux.targets import (NpuTarget, list_targets, parse_target,
                          resolve_target, target_by_device_id)


def _tiny_relu_graph():
    gb = GraphBuilder("n00_relu")
    gb.add_input("x", (1, 4, 4), "float16")
    gb.set_shape("y", (1, 4, 4), "float16")
    gb.add_op("Relu", ["x"], ["y"], name="relu")
    gb.add_output("y", (1, 4, 4), "float16")
    return export_ir(gb.build(), weight_dtype="float16")


def _tiny_mlp_graph():
    gb = GraphBuilder("n00_mlp")
    gb.add_input("x", (1, 8), "float16")
    w = (np.arange(64, dtype=np.float32).reshape(8, 8) / 64.0).astype(np.float16)
    gb.add_weight("w", w)
    gb.set_shape("h", (1, 8), "float16")
    gb.add_op("MatMul", ["x", "w"], ["h"])
    gb.set_shape("y", (1, 8), "float16")
    gb.add_op("Relu", ["h"], ["y"], name="relu")
    gb.add_output("y", (1, 8), "float16")
    return gb.build()


def test_target_table_covers_ultra_gen2_gen3():
    t3720 = parse_target("3720")
    t4000 = parse_target("4000")
    t5010 = parse_target("5010")
    t5020 = parse_target("5020")
    assert t3720.device_ids == (0x7D1D, 0xAD1D)
    assert t4000.device_id == 0x643E
    assert t5010.device_id == 0xB03E
    assert t5020.device_id == 0xFD3E
    assert [t.platform for t in list_targets()] == ["3720", "4000", "5010", "5020"]
    assert target_by_device_id(0x643E) == t4000
    assert target_by_device_id(0xAD1D) == t3720


@pytest.mark.parametrize("spec,platform", [
    ("4000", "4000"),
    ("NPU4000", "4000"),
    ("npu_5010", "5010"),
    ("0x643e", "4000"),
    (0xFD3E, "5020"),
    (parse_target("3720"), "3720"),
])
def test_parse_target_forms(spec, platform):
    assert parse_target(spec).platform == platform


def test_parse_target_rejects_unknown():
    with pytest.raises(KeyError):
        parse_target("9999")
    with pytest.raises(KeyError):
        parse_target(0x1234)


def test_resolve_target_env_beats_local(monkeypatch):
    monkeypatch.setenv("NPUX_NPU_TARGET", "5010")
    assert resolve_target().platform == "5010"
    monkeypatch.setenv("NPUX_NPU_TARGET", "0x643e")
    assert resolve_target().platform == "4000"


def test_resolve_target_falls_back_to_detected(monkeypatch):
    import npux.targets as targets

    monkeypatch.delenv("NPUX_NPU_TARGET", raising=False)
    monkeypatch.setattr(targets, "detect_target", lambda: targets.target_by_platform("4000"))
    assert resolve_target().platform == "4000"


def test_compiler_target_device_desc():
    for platform, device_id, tiles in (
        ("3720", 0x7D1D, 2),
        ("4000", 0x643E, 6),
        ("5010", 0xB03E, 3),
        ("5020", 0xFD3E, 1),
    ):
        c = vcl.Compiler(target=platform)
        try:
            assert c.info.target == platform
            assert c.info.device_id == device_id
            assert c.info.tiles == tiles
            assert c.target is not None and c.target.platform == platform
        finally:
            c.close()
    c = vcl.Compiler(device_id=0x643E)
    try:
        assert c.info.target == "4000"
        assert c.info.tiles == 6
    finally:
        c.close()


@pytest.mark.parametrize("platform", ["3720", "4000", "5010", "5020"])
def test_cross_target_offline_compile_and_compat(platform, tmp_path):
    xml, weights = _tiny_relu_graph()
    ins = [vcl.TensorSpec(0, "f16", 3)]
    outs = [vcl.TensorSpec(0, "f16", 3)]
    c = vcl.Compiler(target=platform)
    try:
        blob = c.compile(xml, weights, ins, outs)
    finally:
        c.close()
    assert len(blob) > 1000
    path = tmp_path / f"relu_{platform}.blob"
    path.write_bytes(blob)
    info = compat.read_compatibility(str(path))
    assert info["compiler"] == "8.4"
    assert info["npu"] == platform
    assert info["raw"].startswith(f"compiler=8.4;npu={platform};")
    assert "t" in info and "elf" in info and "mi" in info
    assert compat.check_blob(str(path), target=platform)["ok"] is True
    wrong = "5010" if platform != "5010" else "4000"
    with pytest.raises(compat.CompatError):
        compat.check_blob(str(path), target=wrong)


def test_npu_backend_offline_compile_meta_and_cache_tag(tmp_path):
    backend = NpuBackend()
    backend._compiler = vcl.Compiler(target="4000")
    try:
        blob, meta, ports = backend.compile_blob(_tiny_mlp_graph(), dtype="float16")
        assert meta["target"] == "4000"
        assert meta["device_id"] == 0x643E
        assert meta["tiles"] == 6
        assert ports == (["x"], ["y"])
        assert backend.cache_tag == "target=4000;compiler=8.4"
        path = tmp_path / "mlp_4000.blob"
        path.write_bytes(blob)
        assert compat.read_compatibility(str(path))["npu"] == "4000"
    finally:
        backend._compiler.close()