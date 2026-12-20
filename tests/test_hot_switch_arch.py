"""跨架构零编译切换：RuntimeSwitcher + TorchExportRunner 裸权重模板。

用两个不同架构（MLP / Conv+GroupNorm）真编译一次模板落盘，然后清空进程内缓存：
  * 激活 MLP：从磁盘模板加载 misses=0，输出与 PyTorch 对拍一致；
  * 切到 Conv：另一个架构模板命中 misses=0，输出对拍一致；
  * 切回 MLP：直接复用缓存 bundle（builder 不再调用）；
  * 第三个架构触发 LRU 淘汰旧 bundle 并调用 release 释放；
  * 模板缺失：compile(allow_compile=False) 失败 → HotSwitchError，原 active 不变；
  * 要求 0 编译时若 builder 触发编译（misses>0）→ 拒绝切换、原 active 不变；
    模板落盘后再次切换即可 0 编译命中。
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from npux import zero

_rt = zero.Runtime()  # 先 zeInit，再 import torch

import torch
import torch.nn as nn

import npux.frontend.torch_export as te
from npux.hot_switch import HotSwitchError, HotSwitchState, RuntimeSwitcher

B = 2


def _cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _out(runner, x):
    out = runner.run(x)
    return np.asarray(out[0] if isinstance(out, (tuple, list)) else out)


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class TinyMLP3(nn.Module):
    """与 TinyMLP 拓扑不同的第三个 MLP 架构（用于 LRU 淘汰测试）。"""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 12)
        self.fc2 = nn.Linear(12, 4)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


class TinyConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(4, 8, 3, padding=1)
        self.gn = nn.GroupNorm(4, 8, eps=1e-6)
        self.c2 = nn.Conv2d(8, 4, 1)

    def forward(self, x):
        return self.c2(torch.nn.functional.silu(self.gn(self.c1(x))))


def _new_runner(module, example, *, allow_compile: bool):
    runner = te.TorchExportRunner.from_module(
        module, (example,), dtype="float32", external_weights=True,
        compile_now=False, fallback_device="cpu", compile_cache=True,
    )
    runner.compile(allow_compile=allow_compile)
    if runner.degraded:
        raise RuntimeError(f"模板缺失或编译失败: {runner.compile_errors}")
    return runner


def test_cross_architecture_zero_compile_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("NPUX_FRONTEND_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("NPUX_BLOB_CACHE", "1")
    monkeypatch.delenv("NPUX_DISALLOW_RUNTIME_COMPILE", raising=False)
    te._COMPILE_CACHE.clear()

    torch.manual_seed(0)
    x_mlp = torch.randn(B, 8)
    x_conv = torch.randn(1, 4, 8, 8)

    # ---------- 预处理：两种架构各真编译一次模板并落盘（模拟历史运行/离线缓存） ----------
    for cls, example in ((TinyMLP, x_mlp), (TinyConv, x_conv), (TinyMLP3, x_mlp)):
        m = cls().eval()
        r = _new_runner(m, example, allow_compile=True)
        assert r.compile_cache_misses == 1, (cls.__name__, r.compile_cache_misses)
        r.close()
    te._COMPILE_CACHE.clear()  # 清掉进程内缓存，只留磁盘模板：验证真的零编译加载

    builds = []
    refreshed = []
    released = []
    logs = []

    def make_builder(cls, example, *, allow_compile=False):
        def builder(ckpt_path, **kwargs):
            builds.append((cls.__name__, ckpt_path))
            torch.manual_seed(len(builds) + 10)
            m = cls().eval()
            r = _new_runner(m, example, allow_compile=allow_compile)
            if not allow_compile:
                assert r.compile_cache_misses == 0, (
                    f"{cls.__name__} 应命中模板，实际 misses={r.compile_cache_misses}")
            return {"runner": r, "module": m, "example": example}
        return builder

    def release(key, bundle):
        released.append(key)
        bundle["runner"].close()

    switcher = RuntimeSwitcher(max_size=2, release=release,
                               state=HotSwitchState(), log=logs.append)

    # ---------- 1) 激活架构 A（MLP）：磁盘模板命中，0 编译 ----------
    b_mlp, info = switcher.activate(
        "mlp", "mlp_a.safetensors",
        builder=make_builder(TinyMLP, x_mlp),
    )
    assert info["architecture"] == "mlp" and info["built"] and not info["cached"]
    assert info["zero_compile"] is True and info["compile_misses"] == 0, info
    r_mlp = b_mlp["runner"]
    assert r_mlp.compile_cache_misses == 0 and r_mlp.compile_disk_hits == 1
    with torch.no_grad():
        ref_mlp = b_mlp["module"](x_mlp).numpy()
    out_mlp = _out(r_mlp, x_mlp)
    assert np.max(np.abs(out_mlp - ref_mlp)) < 1e-3 and _cos(out_mlp, ref_mlp) > 0.9999

    # ---------- 2) 跨架构切到 Conv+GroupNorm：另一套模板命中，0 编译 ----------
    b_conv, info2 = switcher.activate(
        "conv", "conv_a.safetensors",
        builder=make_builder(TinyConv, x_conv),
    )
    assert info2["built"] and info2["zero_compile"] and info2["compile_misses"] == 0
    r_conv = b_conv["runner"]
    assert r_conv.compile_cache_misses == 0
    with torch.no_grad():
        ref_conv = b_conv["module"](x_conv).numpy()
    out_conv = _out(r_conv, x_conv)
    assert np.max(np.abs(out_conv - ref_conv)) < 5e-3 and _cos(out_conv, ref_conv) > 0.9999
    assert len(builds) == 2
    assert len(switcher.cache) == 2
    assert switcher.state.snapshot()["last_architecture"] == "conv"

    # ---------- 3) 切回 MLP：命中 bundle 缓存，builder 不再调用 ----------
    b_mlp_again, info3 = switcher.activate(
        "mlp", "mlp_a.safetensors",
        builder=make_builder(TinyMLP, x_mlp),
    )
    assert info3["cached"] is True and info3["built"] is False
    assert b_mlp_again is b_mlp
    assert len(builds) == 2  # 没有重新构建
    out_mlp2 = _out(b_mlp_again["runner"], x_mlp)
    assert _cos(out_mlp2, ref_mlp) > 0.9999

    # ---------- 4) 第三个架构触发 LRU 淘汰：释放旧 Conv bundle ----------
    b_third, info4 = switcher.activate(
        "mlp3", "mlp3_a.safetensors",
        builder=make_builder(TinyMLP3, x_mlp),
    )
    assert info4["built"] and info4["zero_compile"] and info4["compile_misses"] == 0
    assert len(switcher.cache) == 2
    assert len(info4["evicted"]) == 1
    assert len(released) == 1 and "conv" in released[0]
    assert switcher.cache.active_key == ("mlp3", os.path.normcase(os.path.abspath("mlp3_a.safetensors")))

    # ---------- 5) 全新架构模板缺失：失败且原 active 不变 ----------
    class TinyMLPUnseen(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 10)
            self.fc2 = nn.Linear(10, 4)

        def forward(self, x):
            return self.fc2(torch.sin(self.fc1(x)))

    before_key = switcher.cache.active_key
    with pytest.raises(HotSwitchError, match="原 active bundle 保持"):
        switcher.activate(
            "unseen", "unseen.safetensors",
            builder=make_builder(TinyMLPUnseen, x_mlp, allow_compile=False),
        )
    assert switcher.cache.active_key == before_key
    assert switcher.state.snapshot()["last_error"] is not None

    # ---------- 6) require_zero_compile 默认强制：builder 若现编一次则拒绝切换 ----------
    # 用 TinyMLPUnseen 以 allow_compile=True 构建（会编译 1 次模板并落盘），
    # 但默认 require_zero_compile=True 必须拒绝这次切换且原 active 不变。
    with pytest.raises(HotSwitchError, match="要求 0 编译"):
        switcher.activate(
            "unseen", "unseen.safetensors",
            builder=make_builder(TinyMLPUnseen, x_mlp, allow_compile=True),
        )
    assert switcher.cache.active_key == before_key
    # 模板已在此次尝试中落盘；再次以 allow_compile=False 构建即可命中模板，0 编译切换成功
    b_unseen, info6 = switcher.activate(
        "unseen", "unseen.safetensors",
        builder=make_builder(TinyMLPUnseen, x_mlp, allow_compile=False),
    )
    assert info6["built"] and info6["zero_compile"] and info6["compile_misses"] == 0
    with torch.no_grad():
        ref_unseen = b_unseen["module"](x_mlp).numpy()
    assert _cos(_out(b_unseen["runner"], x_mlp), ref_unseen) > 0.9999

    # 收尾：清理缓存并释放全部 runner
    switcher.clear()
    assert len(switcher.cache) == 0
    assert logs