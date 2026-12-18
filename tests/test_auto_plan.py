"""S5 代价模型自动 RoutePlan 测试（不依赖 NPU/GPU/ONNX）。"""

from __future__ import annotations

from npux.dynamic.auto_plan import build_auto_route_plan, resolve_route_plan
from npux.dynamic.segment_graph import RoutePlan


def _chain_manifest(n=3, name="unknown-pack"):
    segs = []
    for i in range(n):
        segs.append({
            "name": f"s{i}",
            "inputs": [{"name": "x" if i == 0 else f"t{i - 1}", "shape": [1, 4]}],
            "outputs": [{"name": f"t{i}", "shape": [1, 4]}],
            "weights": [{"name": f"w{i}", "nbytes": 16}],
        })
    return {"name": name, "segments": segs}


def test_auto_plan_dp_forces_single_device_when_switch_is_expensive():
    prof = {
        "s0": {"npu": 10.0, "cpu": 100.0},
        "s1": {"npu": 100.0, "cpu": 10.0},
        "s2": {"npu": 10.0, "cpu": 100.0},
    }
    res = build_auto_route_plan(
        _chain_manifest(3), devices=["npu", "cpu"], profile=prof,
        transfer_us=100.0, boundary_us=50.0, segment_overhead_us=0.0,
    )
    assert res.assignment == {"s0": "npu", "s1": "npu", "s2": "npu"}
    assert res.predicted_us == 120.0
    assert res.breakdown["switches"] == 0
    assert res.plan.meta["source"] == "profile"


def test_auto_plan_dp_switches_when_savings_exceed_copy_and_sync():
    prof = {
        "s0": {"npu": 10.0, "cpu": 100.0},
        "s1": {"npu": 100.0, "cpu": 10.0},
        "s2": {"npu": 10.0, "cpu": 100.0},
    }
    res = build_auto_route_plan(
        _chain_manifest(3), devices=["npu", "cpu"], profile=prof,
        transfer_us=10.0, boundary_us=5.0, segment_overhead_us=0.0,
    )
    assert res.assignment == {"s0": "npu", "s1": "cpu", "s2": "npu"}
    # 30us 计算 + 2 次切换 * (10 + 5)us
    assert res.predicted_us == 60.0
    assert res.breakdown["switches"] == 2
    assert res.breakdown["transfer_us"] == 10.0
    assert res.breakdown["sync_boundary_us"] == 5.0
    assert res.breakdown["switch_cost_us"] == 30.0


def test_auto_plan_adds_segment_overhead_for_extra_segments():
    prof = {"s0": {"cpu": 10.0}, "s1": {"cpu": 10.0}, "s2": {"cpu": 10.0}}
    res = build_auto_route_plan(
        _chain_manifest(3), devices=["cpu"], profile=prof,
        transfer_us=999.0, boundary_us=999.0, segment_overhead_us={"cpu": 5.0},
    )
    # 首段不付额外段开销，后两段各 +5us
    assert res.predicted_us == 40.0
    assert res.breakdown["segment_overhead_us"] == 10.0


def test_auto_plan_uses_known_s5_model_single_segment():
    manifest = _chain_manifest(1, name="bert-base") | {"name": "bert-base"}
    res = build_auto_route_plan(manifest, devices=["npu", "cpu"])
    assert res.plan.meta["known_model"] == "bert-base"
    assert res.assignment == {"s0": "npu"}
    assert abs(res.predicted_us - 13191.3) < 1e-6


def test_resolve_auto_plan_and_route_plan_meta_roundtrip():
    manifest = _chain_manifest(2, name="bert-base")
    p = resolve_route_plan("auto", None, manifest)
    assert isinstance(p, RoutePlan)
    assert p.meta["mode"] == "auto"
    d = p.to_dict()
    assert d["auto"]["predicted_us"] == p.meta["predicted_us"]
    assert d["auto"]["breakdown"]["transfer_us"] == 700.0
    assert d["auto"]["breakdown"]["sync_boundary_us"] == 4696.5

    p2 = resolve_route_plan("auto:cpu", None, manifest)
    assert p2.device_for("s0") == "cpu"
    assert p2.meta["devices_considered"] == ["cpu"]


def test_run_pack_auto_chooses_cpu_for_tiny_pack(tmp_path):
    import numpy as np
    from npux.ir import GraphBuilder
    from npux.dynamic.multi_export import build_segment_pack
    from npux.dynamic.segment_graph import run_pack

    def linear(name, xin, yout, din, dout, seed):
        rng = np.random.default_rng(seed)
        w = rng.standard_normal((din, dout)).astype(np.float32)
        gb = GraphBuilder(name)
        gb.add_input(xin, (1, din), "float32")
        gb.add_weight("w", w)
        gb.add_op("MatMul", [xin, "w"], [yout], name="mm")
        gb.set_shape(yout, (1, dout), "float32")
        gb.add_output(yout, (1, dout), "float32")
        return gb.build(), w

    ga, w1 = linear("a", "x", "h", 4, 5, 1)
    gb, w2 = linear("b", "h", "y", 5, 3, 2)
    out_dir = str(tmp_path / "tiny_auto")
    build_segment_pack([{"graph": ga, "name": "a"}, {"graph": gb, "name": "b"}],
                       out_dir, weight_dtype="float32", log=lambda s: None)
    x = np.random.default_rng(3).standard_normal((1, 4)).astype(np.float32)
    out, stats = run_pack(out_dir, {"x": x}, plan="auto", fallback=None, log=lambda s: None)
    assert stats["plan"]["auto"]["mode"] == "auto"
    assert stats["devices"] == ["cpu"]
    assert [r["device"] for r in stats["record"]] == ["cpu", "cpu"]
    np.testing.assert_allclose(out["y"], (x @ w1) @ w2, atol=1e-4, rtol=1e-4)