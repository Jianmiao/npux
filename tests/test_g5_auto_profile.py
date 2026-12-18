"""G5：未知新模型自动路由（自动采集 profile、模型指纹校验、缓存复用）。"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import numpy as np

from npux.dynamic.auto_plan import (
    build_auto_route_plan,
    ensure_auto_profile,
    model_fingerprint,
    profile_pack,
    save_profile,
)
from npux.ir import GraphBuilder
from npux.dynamic.multi_export import build_segment_pack


def _linear(nm, xin, yout, din, dout, seed):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((din, dout)).astype(np.float32)
    gb = GraphBuilder(nm)
    gb.add_input(xin, (1, din), "float32")
    gb.add_weight("w", w)
    gb.add_op("MatMul", [xin, "w"], [yout], name="mm")
    gb.set_shape(yout, (1, dout), "float32")
    gb.add_output(yout, (1, dout), "float32")
    return gb.build(), w


def _tiny_pack(tmp_path, name="unknown_g5"):
    ga, w1 = _linear("a", "x", "h", 4, 5, 1)
    gb, w2 = _linear("b", "h", "y", 5, 3, 2)
    out_dir = str(tmp_path / name)
    pack = build_segment_pack(
        [{"graph": ga, "name": "a"}, {"graph": gb, "name": "b"}],
        out_dir, weight_dtype="float32", log=lambda s: None,
    )
    return pack, out_dir, w1, w2


def _x(seed=3):
    return np.random.default_rng(seed).standard_normal((1, 4)).astype(np.float32)


def test_model_fingerprint_stable_and_sensitive():
    manifest = {
        "name": "unknown-model",
        "weight_dtype": "float16",
        "pool_bytes": 128,
        "segments": [{
            "name": "s0", "blob_bytes": 1024,
            "inputs": [{"name": "x", "shape": [1, 4], "dtype": "float32"}],
            "outputs": [{"name": "y", "shape": [1, 4], "dtype": "float32"}],
            "weights": [{"name": "w", "shape": [4, 4], "offset": 0, "nbytes": 64,
                         "dtype": "float16"}],
        }],
    }
    fp1 = model_fingerprint(manifest)
    assert fp1 == model_fingerprint(copy.deepcopy(manifest))
    assert len(fp1) == 24
    changed_w = copy.deepcopy(manifest)
    changed_w["segments"][0]["weights"][0]["offset"] = 64
    assert model_fingerprint(changed_w) != fp1
    changed_io = copy.deepcopy(manifest)
    changed_io["segments"][0]["inputs"][0]["shape"] = [1, 8]
    assert model_fingerprint(changed_io) != fp1
    changed_name = copy.deepcopy(manifest)
    changed_name["name"] = "another-model"
    assert model_fingerprint(changed_name) != fp1


def test_profile_has_fingerprint_and_stale_profile_triggers_reprofile(tmp_path):
    pack, out_dir, _, _ = _tiny_pack(tmp_path)
    x = _x()
    fp = model_fingerprint(pack)
    prof = profile_pack(pack, {"x": x}, devices=["cpu"], repeat=1, warmup=0,
                        log=lambda s: None)
    assert prof["model_fingerprint"] == fp
    assert prof["segment_times_include_overhead"] is True
    save_profile(os.path.join(out_dir, "profile.json"), prof)

    ok = build_auto_route_plan(pack, devices=["cpu"])
    assert ok.plan.meta["profile"]["cells_used"] == 2
    assert ok.plan.meta["profile"]["ignored"] is None
    assert ok.plan.meta["profile"]["model_fingerprint"] == fp
    assert ok.plan.meta["source"] == "profile"
    # profile 实测时间已含段开销，不再二次叠加 S5 overhead
    assert ok.breakdown["segment_overhead_us"] == 0.0

    # 破坏指纹：旧 profile 被忽略
    bad = dict(prof, model_fingerprint="deadbeef", fingerprint="deadbeef")
    save_profile(os.path.join(out_dir, "profile.json"), bad)
    stale = build_auto_route_plan(pack, devices=["cpu"])
    assert stale.plan.meta["profile"]["cells_used"] == 0
    assert "fingerprint mismatch" in stale.plan.meta["profile"]["ignored"]

    # 自动采集覆盖失效 profile，并写回正确指纹
    newp = ensure_auto_profile(pack, {"x": x}, devices=["cpu"], repeat=1, warmup=0,
                               log=lambda s: None)
    assert newp is not None and newp["model_fingerprint"] == fp
    saved = json.load(open(os.path.join(out_dir, "profile.json"), encoding="utf-8"))
    assert saved["model_fingerprint"] == fp
    after = build_auto_route_plan(pack, devices=["cpu"])
    assert after.plan.meta["profile"]["cells_used"] == 2
    assert after.plan.meta["source"] == "profile"
    # 再次调用命中缓存
    assert ensure_auto_profile(pack, {"x": x}, devices=["cpu"], repeat=1, warmup=0,
                              log=lambda s: None) is None


def test_run_pack_auto_profiles_by_default_and_can_disable(tmp_path):
    from npux.dynamic.segment_graph import run_pack

    pack, out_dir, w1, w2 = _tiny_pack(tmp_path, name="tiny_g5_auto")
    x = _x()
    prof_path = os.path.join(out_dir, "profile.json")
    assert not os.path.exists(prof_path)

    # 关闭自动采集：不产生 profile.json，退回旧通用估计
    out0, st0 = run_pack(
        out_dir, {"x": x}, plan="auto:cpu", fallback=None, auto_profile=False,
        log=lambda s: None,
    )
    assert not os.path.exists(prof_path)
    assert "auto_profile" not in st0
    assert st0["plan"]["auto"]["source"] == "generic-fit"
    np.testing.assert_allclose(out0["y"], (x @ w1) @ w2, atol=1e-4, rtol=1e-4)

    # 默认（auto_profile=None）：未知模型自动采集并缓存，无需手写配置
    out1, st1 = run_pack(
        out_dir, {"x": x}, plan="auto:cpu", fallback=None, auto_profile=None,
        profile_repeat=1, profile_warmup=0, log=lambda s: None,
    )
    assert os.path.isfile(prof_path)
    assert st1["auto_profile"]["devices"] == ["cpu"]
    assert st1["plan"]["auto"]["source"] == "profile"
    assert st1["plan"]["auto"]["profile"]["cells_used"] == 2
    assert st1["plan"]["auto"]["profile"]["model_fingerprint"] == model_fingerprint(pack)
    np.testing.assert_allclose(out1["y"], (x @ w1) @ w2, atol=1e-4, rtol=1e-4)

    # 二次运行命中 profile 缓存，不再采集
    out2, st2 = run_pack(
        out_dir, {"x": x}, plan="auto:cpu", fallback=None, auto_profile=None,
        profile_repeat=1, profile_warmup=0, log=lambda s: None,
    )
    assert "auto_profile" not in st2
    assert st2["plan"]["auto"]["profile"]["cells_used"] == 2
    np.testing.assert_allclose(out2["y"], out1["y"], atol=0, rtol=0)


def test_cli_auto_profiles_without_flag_and_no_auto_profile_switch(tmp_path):
    _, out_dir, w1, w2 = _tiny_pack(tmp_path, name="tiny_g5_cli")
    x = _x()
    xp = str(tmp_path / "x.npy")
    yp = str(tmp_path / "y.npy")
    np.save(xp, x)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prof_path = os.path.join(out_dir, "profile.json")

    cmd = [sys.executable, "-m", "npux.dynamic.cli", "run", out_dir,
           "--plan", "auto:cpu", "--fallback", "none", "--profile-repeat", "1",
           "--profile-warmup", "0", "--input", f"x={xp}", "--out", yp]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)
    assert os.path.isfile(prof_path)
    assert summary["auto_profile"]["devices"] == ["cpu"]
    assert summary["plan"]["auto"]["profile"]["cells_used"] == 2
    np.testing.assert_allclose(np.load(yp), (x @ w1) @ w2, atol=1e-4, rtol=1e-4)

    # 可选关闭：--no-auto-profile 不采集
    os.remove(prof_path)
    cmd2 = [sys.executable, "-m", "npux.dynamic.cli", "run", out_dir,
            "--plan", "auto:cpu", "--no-auto-profile", "--fallback", "none",
            "--input", f"x={xp}", "--out", yp]
    r2 = subprocess.run(cmd2, cwd=repo, capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr
    s2 = json.loads(r2.stdout)
    assert not os.path.exists(prof_path)
    assert "auto_profile" not in s2
    assert s2["plan"]["auto"]["source"] == "generic-fit"