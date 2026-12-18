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


def _tiny_pack(tmp_path, name="tiny_auto"):
    import numpy as np
    from npux.ir import GraphBuilder
    from npux.dynamic.multi_export import build_segment_pack

    def linear(nm, xin, yout, din, dout, seed):
        rng = np.random.default_rng(seed)
        w = rng.standard_normal((din, dout)).astype(np.float32)
        gb = GraphBuilder(nm)
        gb.add_input(xin, (1, din), "float32")
        gb.add_weight("w", w)
        gb.add_op("MatMul", [xin, "w"], [yout], name="mm")
        gb.set_shape(yout, (1, dout), "float32")
        gb.add_output(yout, (1, dout), "float32")
        return gb.build(), w

    ga, w1 = linear("a", "x", "h", 4, 5, 1)
    gb, w2 = linear("b", "h", "y", 5, 3, 2)
    out_dir = str(tmp_path / name)
    pack = build_segment_pack([{"graph": ga, "name": "a"}, {"graph": gb, "name": "b"}],
                              out_dir, weight_dtype="float32", log=lambda s: None)
    return pack, out_dir, w1, w2


def test_profile_json_auto_detected_and_stale_ignored(tmp_path):
    import json
    from npux.dynamic.auto_plan import load_profile, save_profile

    manifest = _chain_manifest(1, name="new-model") | {"fingerprint": "fp-1"}
    pfile = str(tmp_path / "profile.json")
    save_profile(pfile, {
        "version": 1, "fingerprint": "fp-1",
        "segments": {"s0": {"npu": 10.0, "cpu": 100.0}},
    })
    res = build_auto_route_plan(manifest, base_dir=str(tmp_path))
    assert res.assignment == {"s0": "npu"}
    assert res.plan.meta["source"] == "profile"
    assert res.plan.meta["profile"]["cells_used"] == 2

    # 指纹不匹配（pack 换了权重）→ 忽略旧 profile，退回通用估计
    stale = dict(manifest, fingerprint="fp-2")
    res2 = build_auto_route_plan(stale, base_dir=str(tmp_path))
    assert res2.plan.meta["profile"]["ignored"]
    assert res2.plan.meta["profile"]["cells_used"] == 0
    assert res2.plan.meta["source"] == "generic-fit"
    assert load_profile(pfile)["segments"]["s0"]["npu"] == 10.0


def test_profile_pack_cpu_and_auto_uses_saved_profile(tmp_path):
    import numpy as np
    from npux.dynamic.auto_plan import profile_pack, save_profile
    from npux.dynamic.segment_graph import run_pack

    pack, out_dir, w1, w2 = _tiny_pack(tmp_path)
    x = np.random.default_rng(3).standard_normal((1, 4)).astype(np.float32)
    prof = profile_pack(pack, {"x": x}, devices=["cpu"], repeat=2, warmup=1,
                        log=lambda s: None)
    assert prof["segments"].keys() == {"a", "b"}
    assert all(dm["cpu"] > 0 for dm in prof["segments"].values())
    assert prof["errors"] == {}
    save_profile(out_dir + "/profile.json", prof)

    res = build_auto_route_plan(out_dir)
    assert res.plan.meta["profile"]["cells_used"] == 2
    assert res.plan.meta["source"].startswith("profile")
    assert res.assignment == {"a": "cpu", "b": "cpu"}

    out, stats = run_pack(out_dir, {"x": x}, plan="auto", fallback=None, log=lambda s: None)
    assert stats["devices"] == ["cpu"]
    assert stats["plan"]["auto"]["profile"]["cells_used"] == 2
    np.testing.assert_allclose(out["y"], (x @ w1) @ w2, atol=1e-4, rtol=1e-4)


def test_run_pack_auto_chooses_cpu_for_tiny_pack(tmp_path):
    import numpy as np
    from npux.dynamic.segment_graph import run_pack

    _, out_dir, w1, w2 = _tiny_pack(tmp_path)
    x = np.random.default_rng(3).standard_normal((1, 4)).astype(np.float32)
    out, stats = run_pack(out_dir, {"x": x}, plan="auto", fallback=None, log=lambda s: None)
    assert stats["plan"]["auto"]["mode"] == "auto"
    assert stats["devices"] == ["cpu"]
    assert [r["device"] for r in stats["record"]] == ["cpu", "cpu"]
    np.testing.assert_allclose(out["y"], (x @ w1) @ w2, atol=1e-4, rtol=1e-4)


def test_cli_profile_then_auto_run(tmp_path):
    import json
    import os
    import subprocess
    import sys
    import numpy as np

    _, out_dir, w1, w2 = _tiny_pack(tmp_path)
    x = np.random.default_rng(3).standard_normal((1, 4)).astype(np.float32)
    xp = str(tmp_path / "x.npy")
    yp = str(tmp_path / "y.npy")
    np.save(xp, x)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [sys.executable, "-m", "npux.dynamic.cli", "profile", out_dir,
           "--input", f"x={xp}", "--devices", "cpu", "--repeat", "2", "--warmup", "1"]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    prof = json.loads(r.stdout)
    assert os.path.isfile(os.path.join(out_dir, "profile.json"))
    assert prof["segments"].keys() == {"a", "b"}

    cmd = [sys.executable, "-m", "npux.dynamic.cli", "run", out_dir,
           "--plan", "auto", "--fallback", "none", "--input", f"x={xp}", "--out", yp]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)
    assert summary["devices"] == ["cpu"]
    assert summary["plan"]["auto"]["profile"]["cells_used"] == 2
    np.testing.assert_allclose(np.load(yp), (x @ w1) @ w2, atol=1e-4, rtol=1e-4)


def test_ensure_auto_profile_captures_missing_and_skips_complete(tmp_path):
    import os
    import numpy as np
    from npux.dynamic.auto_plan import build_auto_route_plan, ensure_auto_profile

    pack, out_dir, _, _ = _tiny_pack(tmp_path, name="tiny_auto_profile")
    x = np.random.default_rng(3).standard_normal((1, 4)).astype(np.float32)
    before = build_auto_route_plan(out_dir, devices=["cpu"])
    assert before.plan.meta["profile"]["cells_used"] == 0
    prof = ensure_auto_profile(
        pack, {"x": x}, devices=["cpu"], repeat=1, warmup=0, log=lambda s: None)
    assert prof is not None
    assert prof["segments"].keys() == {"a", "b"}
    assert prof["errors"] == {}
    assert os.path.isfile(os.path.join(out_dir, "profile.json"))
    # 第二次：已有完整 profile，跳过重复采集
    again = ensure_auto_profile(
        pack, {"x": x}, devices=["cpu"], repeat=1, warmup=0, log=lambda s: None)
    assert again is None
    after = build_auto_route_plan(out_dir, devices=["cpu"])
    assert after.plan.meta["source"] == "profile"
    assert after.assignment == {"a": "cpu", "b": "cpu"}


def test_run_pack_auto_profile_and_cli_flag(tmp_path):
    import json
    import os
    import subprocess
    import sys
    import numpy as np
    from npux.dynamic.segment_graph import run_pack

    _, out_dir, w1, w2 = _tiny_pack(tmp_path, name="tiny_auto_capture")
    x = np.random.default_rng(3).standard_normal((1, 4)).astype(np.float32)
    out, stats = run_pack(
        out_dir, {"x": x}, plan="auto:cpu", fallback=None,
        auto_profile=True, profile_repeat=1, profile_warmup=0,
        log=lambda s: None,
    )
    assert os.path.isfile(os.path.join(out_dir, "profile.json"))
    assert stats["auto_profile"]["devices"] == ["cpu"]
    assert stats["plan"]["auto"]["profile"]["cells_used"] == 2
    assert stats["devices"] == ["cpu"]
    np.testing.assert_allclose(out["y"], (x @ w1) @ w2, atol=1e-4, rtol=1e-4)

    # CLI：删掉 profile 后用 --plan auto --auto-profile 自动采集再路由
    os.remove(os.path.join(out_dir, "profile.json"))
    xp = str(tmp_path / "x.npy")
    yp = str(tmp_path / "y.npy")
    np.save(xp, x)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [sys.executable, "-m", "npux.dynamic.cli", "run", out_dir,
           "--plan", "auto:cpu", "--auto-profile", "--profile-repeat", "1",
           "--profile-warmup", "0", "--fallback", "none",
           "--input", f"x={xp}", "--out", yp]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)
    assert summary["auto_profile"]["devices"] == ["cpu"]
    assert summary["plan"]["auto"]["profile"]["cells_used"] == 2
    np.testing.assert_allclose(np.load(yp), (x @ w1) @ w2, atol=1e-4, rtol=1e-4)