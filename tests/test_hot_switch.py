"""项目级热切换公共 API 单测：HotSwitchState / RuntimeBundleCache / switch_unet_weights / CLI 参数。"""
from __future__ import annotations

import os

import pytest

from npux.hot_switch import (
    HotSwitchError,
    HotSwitchState,
    RuntimeBundleCache,
    _parse_loras,
    build_parser,
    bundle_cache_limit,
    checkpoint_key,
    switch_unet_weights,
)


class FakeUNetRuntime:
    """内存版 DynamicUNetRuntime：两遍校验后再写池，行为与真实 refill_weights 一致。"""

    def __init__(self, ckpt, ckpts, loras=None):
        self.ckpt = ckpt
        self.loras = loras
        self._ckpts = ckpts  # abs path -> {name: tuple}
        self.pool = dict(ckpts[checkpoint_key(ckpt)])
        self.calls = []
        self.fail_rollback_to = None

    def refill_weights(self, ckpt, loras=None):
        self.calls.append((ckpt, loras))
        if self.fail_rollback_to is not None and os.path.normcase(ckpt) == os.path.normcase(self.fail_rollback_to):
            raise RuntimeError("simulated rollback failure")
        data = self._ckpts.get(checkpoint_key(ckpt))
        if data is None:
            raise ValueError(f"未知 checkpoint {ckpt}")
        bad = []
        for k, old in self.pool.items():
            arr = data.get(k)
            if arr is None or len(arr) != len(old):
                bad.append(k)
        if bad:
            raise ValueError(f"shape 不符: {bad}")
        self.pool = {k: tuple(v) for k, v in data.items()}
        self.ckpt = ckpt
        self.loras = loras
        return {
            "ckpt": ckpt, "fill_s": 0.125, "n_weights": len(self.pool),
            "lora_hits": 0 if loras is None else len(loras), "at": 0.0,
        }


def _mk_file(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"fake")
    return str(p)


def test_state_and_cache_lru():
    state = HotSwitchState(active_path="/tmp/old.safetensors")
    snap = state.snapshot()
    assert snap["generation"] == 1 and snap["switch_count"] == 0
    assert state.is_active("/tmp/old.safetensors")
    assert not state.is_active("/tmp/other.safetensors")
    state.commit("/tmp/new.safetensors", elapsed_s=1.234, info={"x": 1})
    snap = state.snapshot()
    assert snap["generation"] == 2 and snap["switch_count"] == 1
    assert snap["last_switch_s"] == 1.234
    assert snap["last_info"] == {"x": 1}
    assert state.is_active("/tmp/new.safetensors")
    state.fail("/tmp/bad.safetensors", ValueError("bad"))
    assert "ValueError" in state.snapshot()["last_error"]["error"]
    state.commit("/tmp/ok.safetensors")
    assert state.snapshot()["last_error"] is None

    released = []

    def release(key, payload):
        released.append((key, payload))
        if key == "boom":
            raise RuntimeError("release failed")

    cache = RuntimeBundleCache(max_size=2, release=release)
    assert cache.put("a", 1) == []
    assert cache.put("b", 2) == []
    assert len(cache) == 2 and set(cache.keys()) == {"a", "b"}
    cache.set_active("b")
    assert cache.put("c", 3) == ["a"]
    assert set(cache.keys()) == {"b", "c"}
    assert cache.get("b") == 2  # touch b，保持最近
    assert cache.put("d", 4) == ["c"]
    assert cache.get("missing") is None
    assert cache.peek("b") == 2
    assert cache.pop("b") == 2
    assert len(cache) == 1
    assert cache.put("boom", 9) == []
    cache.pop("boom")  # release 抛错不应打断 pop，记录到 release_errors
    assert cache.release_errors and cache.release_errors[-1]["key"] == "boom"
    cache.put("e", 5)
    cache.clear()
    assert len(cache) == 0
    assert len(released) >= 4

    # 上限 1 + active 固定：新插入的非 active 会被立即淘汰，active 永不被淘汰
    cache1 = RuntimeBundleCache(max_size=1, release=lambda k, v: None)
    cache1.put("active", 1)
    cache1.set_active("active")
    assert cache1.put("new", 2) == ["new"]
    assert cache1.keys() == ["active"]

    # env 动态读取
    old = os.environ.get("NPUX_BUNDLE_CACHE")
    try:
        os.environ["NPUX_BUNDLE_CACHE"] = "3"
        assert bundle_cache_limit() == 3
        os.environ["NPUX_BUNDLE_CACHE"] = "bad"
        assert bundle_cache_limit() == 2
    finally:
        if old is None:
            os.environ.pop("NPUX_BUNDLE_CACHE", None)
        else:
            os.environ["NPUX_BUNDLE_CACHE"] = old
    assert checkpoint_key("/tmp/x") == os.path.normcase(os.path.abspath("/tmp/x"))


def test_switch_unet_weights_success_and_validation(tmp_path):
    old_p = _mk_file(tmp_path, "old.safetensors")
    new_p = _mk_file(tmp_path, "new.safetensors")
    bad_p = _mk_file(tmp_path, "bad.safetensors")
    ckpts = {
        os.path.normcase(os.path.abspath(old_p)): {"w": (1.0, 2.0)},
        os.path.normcase(os.path.abspath(new_p)): {"w": (3.0, 4.0)},
        os.path.normcase(os.path.abspath(bad_p)): {"w": (5.0,)},  # shape 不符
    }
    rt = FakeUNetRuntime(old_p, ckpts, loras=[("loraA", 0.5)])
    state = HotSwitchState(active_path=old_p)
    refreshed = []
    logs = []
    res = switch_unet_weights(
        rt, new_p, loras=[("loraB", 0.8)],
        extra_refresh=lambda p: refreshed.append(p),
        state=state, log=logs.append,
    )
    assert rt.pool == {"w": (3.0, 4.0)}
    assert rt.ckpt == new_p and rt.loras == [("loraB", 0.8)]
    assert refreshed == [new_p]
    assert res["n_weights"] == 1 and res["lora_hits"] == 1
    assert res["ckpt"] == new_p and res["ckpt_name"] == "new.safetensors"
    assert res["generation"] == 2 and res["switch_count"] == 1
    assert res["fill_s"] == 0.125 and res["total_s"] >= 0
    assert state.snapshot()["last_error"] is None
    assert logs and "zero-compile" in logs[-1]

    # 形状不符：refill 抛错且池保持不变；state 记失败，generation 不涨
    before_ckpt = rt.ckpt
    with pytest.raises(HotSwitchError, match="共享池保持原权重"):
        switch_unet_weights(rt, bad_p, state=state)
    assert rt.ckpt == before_ckpt and rt.pool == {"w": (3.0, 4.0)}
    assert state.snapshot()["generation"] == 2 and state.snapshot()["switch_count"] == 1
    assert state.snapshot()["last_error"] is not None

    # 不存在文件直接报错
    with pytest.raises(HotSwitchError, match="不存在"):
        switch_unet_weights(rt, str(tmp_path / "missing.safetensors"), state=state)


def test_switch_unet_weights_extra_refresh_rollback(tmp_path):
    old_p = _mk_file(tmp_path, "old.safetensors")
    new_p = _mk_file(tmp_path, "new.safetensors")
    ckpts = {
        os.path.normcase(os.path.abspath(old_p)): {"w": (1.0, 2.0)},
        os.path.normcase(os.path.abspath(new_p)): {"w": (3.0, 4.0)},
    }
    rt = FakeUNetRuntime(old_p, ckpts, loras=[("oldLora", 0.7)])
    state = HotSwitchState(active_path=old_p)
    refreshed = []

    def refresh(p):
        refreshed.append(p)
        if os.path.basename(p) == "new.safetensors":
            raise RuntimeError("TE/LE 刷新失败")

    with pytest.raises(HotSwitchError, match="已回滚到 old.safetensors"):
        switch_unet_weights(rt, new_p, loras=[("newLora", 0.1)],
                            extra_refresh=refresh, state=state)
    # 回滚成功：池、ckpt、loras、池外权重都回到旧值
    assert rt.pool == {"w": (1.0, 2.0)}
    assert rt.ckpt == old_p and rt.loras == [("oldLora", 0.7)]
    assert refreshed == [new_p, old_p]
    assert state.snapshot()["generation"] == 1 and state.snapshot()["switch_count"] == 0
    assert state.snapshot()["last_error"] is not None

    # 回滚也失败：明确报告
    rt2 = FakeUNetRuntime(old_p, ckpts, loras=[("oldLora", 0.7)])
    rt2.fail_rollback_to = old_p
    state2 = HotSwitchState(active_path=old_p)

    def refresh2(p):
        if os.path.basename(p) == "new.safetensors":
            raise RuntimeError("TE/LE 刷新失败")

    with pytest.raises(HotSwitchError, match="回滚也失败"):
        switch_unet_weights(rt2, new_p, extra_refresh=refresh2, state=state2)
    assert rt2.pool == {"w": (3.0, 4.0)}  # 无可用回滚时保留新池
    assert state2.snapshot()["generation"] == 1


def test_cli_parser_and_loras():
    ap = build_parser()
    args = ap.parse_args([
        "unet", "--index", "idx.json", "--from-ckpt", "a.safetensors",
        "--to-ckpt", "b.safetensors", "--lora", "x.safetensors:0.8",
        "--lora", "y.safetensors", "--json",
    ])
    assert args.cmd == "unet" and args.index == "idx.json"
    assert args.from_ckpt == "a.safetensors" and args.to_ckpt == "b.safetensors"
    assert args.json is True and args.load_graphs is False
    assert _parse_loras(args.lora) == [("x.safetensors", 0.8), ("y.safetensors", 1.0)]
    assert _parse_loras(None) is None