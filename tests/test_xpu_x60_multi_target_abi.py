"""X60：4000/5010/5020/3720 多目标能力表重标定 + Runtime 跨代 DDI ABI 适配。"""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from npux import zero
from npux.zero import (
    DDI_SLOT_NAMES,
    Graph,
    Runtime,
    ZeroAbiError,
    _GraphArgProps,
    _GraphArgProps2,
    _GraphArgProps3,
    _GraphProps,
    _GraphProps2,
    _max_slot_for_graph_version,
)
from npux.backends.npu import (
    NpuBackend,
    target_capability_doc,
    target_capability_summary,
    target_capability_table,
)

TARGETS = ("3720", "4000", "5010", "5020")


# ---------------------------------------------------------------- 能力表

def test_x60_target_capability_tables_all_targets():
    doc = target_capability_doc()
    assert set(doc["targets"]) == set(TARGETS)
    assert len(doc["op_set"]) == 68
    for p in TARGETS:
        t = doc["targets"][p]
        summary = target_capability_summary(p)
        assert summary["op_count"] == 68
        assert summary["supported_count"] == 67
        assert summary["failed"] == ["ReduceL2"]
        assert summary["mode"] == "query+compile"
        assert summary["compiler"]["id"]
        ops = target_capability_table(p)
        assert len(ops) == 68
        assert ops["Abs"]["ok"] and ops["Add"]["ok"] and ops["Conv"]["ok"]
        assert ops["LayerNormalization"]["compile_ok"]
        assert ops["TopK"]["compile_ok"] and ops["ScatterND"]["compile_ok"]
        assert ops["ReduceL2"]["query_ok"] is False


def test_x60_target_capability_no_cross_target_diff():
    doc = target_capability_doc()
    for p in ("4000", "5010", "5020"):
        diff = doc["diffs_vs_3720"][f"3720->{p}"]
        assert diff == {"only_in_base": [], "only_in_target": []}


def test_x60_backend_supports_uses_target_table():
    b = NpuBackend()
    b._cap_platform = "4000"
    assert b._target_platform() == "4000"
    assert b.supports(SimpleNamespace(type="Abs"))
    assert b.supports(SimpleNamespace(type="LayerNormalization"))
    assert not b.supports(SimpleNamespace(type="ReduceL2"))
    assert not b.supports(SimpleNamespace(type="DefinitelyNotAnOp"))
    # 显式 compiler.target 优先于缓存/环境
    b._compiler = SimpleNamespace(target=SimpleNamespace(platform="5010"))
    assert b._target_platform() == "5010"
    g = SimpleNamespace(ops=[
        SimpleNamespace(type="Abs"),
        SimpleNamespace(type="ReduceL2"),
        SimpleNamespace(type="DefinitelyNotAnOp"),
    ])
    # ReduceL2 已在分目标表里（结论失败），不算「未标定」
    assert b.uncalibrated(g) == ["DefinitelyNotAnOp"]
    assert target_capability_table("no_such_target") == {}


# ---------------------------------------------------------------- DDI ABI

@pytest.mark.parametrize("ver,expected", [
    ((1, 0), 8), ((1, 1), 10), ((1, 2), 11), ((1, 3), 14),
    ((1, 4), 15), ((1, 5), 18), ((1, 6), 19), ((1, 7), 20),
    ((1, 8), 22), ((1, 20), 22), (None, 22),
])
def test_x60_ddi_max_slot_mapping(ver, expected):
    assert _max_slot_for_graph_version(ver) == expected


def test_x60_ddi_slot_names_cover_used_slots():
    for idx in (0, 1, 2, 4, 6, 11, 21, 22):
        assert idx in DDI_SLOT_NAMES


def _make_props_ft(prepare):
    proto = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(_GraphProps))

    def cb(h, p):
        prepare(p.contents)
        return 0

    return proto(cb)


def _make_arg_ft(struct_cls, prepare):
    proto = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
                             ctypes.POINTER(struct_cls))

    def cb(h, idx, p):
        prepare(p.contents, idx)
        return 0

    return proto(cb)


def test_x60_legacy_graph_ext_1_3_props_and_argprops3():
    """B390 的 graph 扩展只到 1.3：没有 GraphGetProperties2/GraphInitialize，走旧属性 API。"""
    rt = Runtime.__new__(Runtime)
    rt._getprops2 = None
    rt._getprops = _make_props_ft(lambda p: (setattr(p, "numGraphArgs", 2)))
    rt._argprops3 = _make_arg_ft(_GraphArgProps3, lambda p, i: (
        setattr(p, "stype", 0xD), setattr(p, "name", b"x" if i == 0 else b"y"),
        setattr(p, "type", 0 if i == 0 else 1),
        p.dims.__setitem__(0, 1), p.dims.__setitem__(1, 8),
        setattr(p, "dims_count", 2),
        setattr(p, "networkPrecision", 2), setattr(p, "networkLayout", 0x1),
    ))
    rt._argprops2 = None
    rt._argprops = None
    assert rt._query_graph_props(ctypes.c_void_p(1)) == (2, 0)
    a0 = rt._query_arg_props(ctypes.c_void_p(1), 0)
    a1 = rt._query_arg_props(ctypes.c_void_p(1), 1)
    assert a0 == {"name": "x", "is_input": True, "shape": (1, 8),
                  "precision_code": 2, "layout_code": 1}
    assert a1["name"] == "y" and a1["is_input"] is False and a1["shape"] == (1, 8)


def test_x60_graph_ext_1_2_scalar_dims_count_zero():
    rt = Runtime.__new__(Runtime)
    rt._argprops3 = _make_arg_ft(_GraphArgProps3, lambda p, i: (
        p.dims.__setitem__(0, 99), setattr(p, "dims_count", 0),
        setattr(p, "name", b"scalar"), setattr(p, "type", 0),
        setattr(p, "networkPrecision", 2), setattr(p, "networkLayout", 0x60),
    ))
    rt._argprops2 = None
    rt._argprops = None
    a = rt._query_arg_props(ctypes.c_void_p(1), 0)
    assert a["shape"] == () and a["name"] == "scalar"


def test_x60_graph_ext_1_1_argprops2_fallback():
    rt = Runtime.__new__(Runtime)
    rt._argprops3 = None
    rt._argprops2 = _make_arg_ft(_GraphArgProps2, lambda p, i: (
        p.dims.__setitem__(0, 1), p.dims.__setitem__(1, 8),
        p.dims.__setitem__(2, 1), p.dims.__setitem__(3, 1), p.dims.__setitem__(4, 1),
        setattr(p, "name", b"x"), setattr(p, "type", 0),
        setattr(p, "networkPrecision", 2), setattr(p, "networkLayout", 0x1),
    ))
    rt._argprops = None
    assert rt._query_arg_props(ctypes.c_void_p(1), 0)["shape"] == (1, 8)


def test_x60_graph_ext_1_0_argprops_fallback():
    rt = Runtime.__new__(Runtime)
    rt._argprops3 = None
    rt._argprops2 = None
    rt._argprops = _make_arg_ft(_GraphArgProps, lambda p, i: (
        p.dims.__setitem__(0, 1), p.dims.__setitem__(1, 16),
        p.dims.__setitem__(2, 1), p.dims.__setitem__(3, 1), p.dims.__setitem__(4, 1),
        setattr(p, "name", b"x"), setattr(p, "type", 0),
        setattr(p, "networkPrecision", 2), setattr(p, "networkLayout", 0x1),
    ))
    assert rt._query_arg_props(ctypes.c_void_p(1), 0)["shape"] == (1, 16)


def test_x60_getprops2_preferred_and_fallback():
    rt = Runtime.__new__(Runtime)
    proto2 = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(_GraphProps2))
    rt._getprops2 = proto2(lambda h, p: (
        setattr(p.contents, "numGraphArgs", 3),
        setattr(p.contents, "initStageRequired", 2), 0)[-1])
    rt._getprops = _make_props_ft(lambda p: setattr(p, "numGraphArgs", 7))
    assert rt._query_graph_props(ctypes.c_void_p(1)) == (3, 2)

    def fail2(h, p):
        return 0x7FFFFFFE

    rt._getprops2 = proto2(fail2)
    assert rt._query_graph_props(ctypes.c_void_p(1)) == (7, 0)


def test_x60_graph_initialize_requires_slot_only_when_stage2():
    g = Graph.__new__(Graph)
    g.init_stage = 2
    g.handle = ctypes.c_void_p(1)

    class R:
        _init = None
        graph_ext_version_text = "1.3"
        ddi_token = "ZE_extension_graph"

    g.rt = R()
    with pytest.raises(ZeroAbiError, match="GraphInitialize"):
        g.initialize()

    # stage=0/1 不调用 GraphInitialize，缺 slot 22 也能继续
    g.init_stage = 0
    g.initialize()


def test_x60_runtime_graph_version_from_extensions():
    rt = Runtime.__new__(Runtime)
    rt.driver_ext_versions = {
        "ZE_extension_graph": (1, 3),
        "ZE_extension_graph_1_1": (1, 1),
        "ZE_extension_graph_1_3": (1, 3),
        "ZE_extension_driver_npu": (1, 0),
    }
    assert rt._graph_version_from_extensions() == (1, 3)
    # 本机 3720 驱动：基础扩展版本号 1.20，命名扩展最高只到 1_8
    rt.driver_ext_versions = {
        "ZE_extension_graph": (1, 20),
        "ZE_extension_graph_1_8": (1, 8),
    }
    assert rt._graph_version_from_extensions() == (1, 20)


# ---------------------------------------------------------------- 真机

def _try_runtime():
    try:
        return zero.Runtime()
    except Exception:  # noqa: BLE001
        return None


def test_x60_runtime_abi_report_and_small_graph():
    rt = _try_runtime()
    if rt is None:
        pytest.skip("当前环境无可用 NPU Runtime")
    rep = rt.abi_report()
    assert rep["missing_required"] == []
    assert rep["target"] in TARGETS
    assert rep["abi_profile"] in {"graph-1.8+", "graph-1.2+", "graph-1.1", "graph-1.0"}
    assert rep["ddi_token"]
    assert rep["ddi_slots_present"]
    # 真机编译 + 加载 + 运行一个 Add 小图，验证新 ABI 路径与执行链路
    from npux.ir import GraphBuilder

    gb = GraphBuilder("x60_abi_smoke")
    x = gb.add_input("x", (1, 8), "float16")
    w = (np.arange(8, dtype=np.float16).reshape(1, 8) * np.float16(0.25))
    gb.add_weight("w", w)
    gb.add_op("Add", [x.name, "w"], ["y"])
    gb.add_output("y", (1, 8), "float16")
    graph = gb.build()

    backend = NpuBackend()
    blob, meta, ports = backend.compile_blob(graph, dtype="float16")
    assert blob and meta["target"] in TARGETS
    cg = backend.load_blob(blob, meta, ports[0], ports[1])
    arr = np.linspace(-2.0, 2.0, 8, dtype=np.float16).reshape(1, 8)
    try:
        out = cg.run({"x": arr})["y"]
    finally:
        cg.close()
    ref = arr.astype(np.float32) + np.arange(8, dtype=np.float32).reshape(1, 8) * 0.25
    assert float(np.max(np.abs(out.astype(np.float32) - ref))) < 2e-2


def test_x60_runtime_target_mismatch_is_rejected():
    rt = _try_runtime()
    if rt is None:
        pytest.skip("当前环境无可用 NPU Runtime")
    local = rt.target.platform if rt.target else None
    other = next((p for p in TARGETS if p != local), None)
    if other is None:
        pytest.skip("未知本机目标")
    with pytest.raises(RuntimeError, match="不在本机 NPU 设备列表中"):
        zero.Runtime(target=other)