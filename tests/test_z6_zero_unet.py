"""Z6：ZeroSDXLUNet 拓扑/任意形状/pad 切回与插件 opt-in 配置测试。

真实 checkpoint 的 80 块建图与数值对拍由 bench/z6_zero_unet_bench.py 覆盖；
这里保持纯 CPU/无大权重依赖，跑得快。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from npux.diffusion.zero_sdxl_unet import (  # noqa: E402
    ZeroSDXLUNet,
    _PlanStep,
    _ShapePlan,
    _pad8,
    build_sdxl_topology,
)


def test_topology_has_80_unique_chunks_and_balanced_skips():
    topo = build_sdxl_topology()
    assert len(topo) == 80
    names = [t.spec.name for t in topo]
    assert len(set(names)) == 80
    # 9 个 input skip push，9 个 output ResBlockCat 各 pop 一个 skip
    assert sum(1 for t in topo if t.push_skip) == 9
    assert sum(1 for t in topo if t.spec.kind == "rescat") == 9
    # 所有分块权重对都有非空且不重复的本地名 / checkpoint 键
    for t in topo:
        assert t.spec.pairs
        assert len({local for local, _rel in t.spec.pairs}) == len(t.spec.pairs)
        assert len({rel for _local, rel in t.spec.pairs}) == len(t.spec.pairs)


def test_zero_unet_accepts_shared_prestartup_runtime(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file
    import npux.zero_runtime as zr

    p = tmp_path / "tiny.safetensors"
    save_file({"model.diffusion_model.out.0.weight": torch.zeros(1)}, str(p))
    seen = {}

    class FakeBackend:
        def __init__(self, kernel_dir=None, runtime=None, verify_hashes=True):
            seen["runtime"] = runtime
            self.runtime = None
            self._err = ""

        def available(self):
            return True

        def get_runtime(self):
            self.runtime = object()
            return self.runtime

    monkeypatch.setattr(zr, "ZeroCompileBackend", FakeBackend)
    drv = object()
    u = ZeroSDXLUNet(str(p), runtime=drv)
    assert seen["runtime"] is drv
    assert u._zr is u._backend.runtime


def _simulate(hp, wp, ctx_len=77):
    class Dummy:
        _ctx_shape = (1, ctx_len, 2048)
    d = Dummy()
    cur = (1, 4, hp, wp)
    skips = []
    residual = None
    for item in build_sdxl_topology():
        _args, out, residual = ZeroSDXLUNet._simulate_shape(
            d, item, cur, skips, residual)
        cur = out
        if item.push_skip:
            skips.append(out)
    return cur, len(skips)


@pytest.mark.parametrize("hp,wp", [(16, 16), (24, 16), (8, 32), (240, 136)])
def test_shape_simulation_arbitrary_multiples_of_8(hp, wp):
    out, left = _simulate(hp, wp)
    assert out == (1, 4, hp, wp)
    assert left == 0


def test_forward_pads_arbitrary_latent_transposes_and_crops():
    h, w = 15, 21
    hp, wp = _pad8(w), _pad8(h)  # internal = (W, H)，与 legacy 转置空间一致
    assert (hp, wp) == (24, 16)
    seen = {}

    def fake_padded(self, xp, temb, context):
        seen["xp"] = xp.copy()
        seen["temb"] = temb
        seen["ctx"] = context
        return xp * 2.0

    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj.forward_padded = fake_padded.__get__(obj, ZeroSDXLUNet)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 4, h, w)).astype(np.float32)
    temb = np.zeros((1, 1280), dtype=np.float32)
    ctx = np.zeros((1, 77, 2048), dtype=np.float32)
    y = obj.forward(x, temb, ctx)

    assert seen["xp"].shape == (1, 4, hp, wp)
    np.testing.assert_array_equal(seen["xp"][:, :, :w, :h],
                                  x.transpose(0, 1, 3, 2))
    assert float(np.abs(seen["xp"][:, :, w:, :]).max()) == 0.0
    assert float(np.abs(seen["xp"][:, :, :, h:]).max()) == 0.0
    assert y.shape == (1, 4, h, w)
    np.testing.assert_allclose(y, x * 2.0, rtol=0, atol=1e-6)


def test_forward_padded_rejects_non_multiple_of_8():
    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    xp = np.zeros((1, 4, 15, 24), dtype=np.float32)
    with pytest.raises(ValueError, match="8 的倍数"):
        obj.forward_padded(xp, np.zeros((1, 1280), np.float32),
                           np.zeros((1, 77, 2048), np.float32))


def test_plan_cache_lru_and_hits_without_real_build():
    from npux.diffusion.zero_sdxl_unet import _ShapePlan

    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj._plans = type("O", (), {"__init__": lambda self: None})()  # 占位
    from collections import OrderedDict
    obj._plans = OrderedDict()
    obj.max_plans = 2
    obj.weight_mode = "f16"
    obj._stats = {"plans_built": 0}
    obj.log = lambda _m: None
    built = []

    def fake_build(key):
        built.append(key)
        return _ShapePlan(key=key, steps=[], build_s=0.0, export_s=0.0,
                          bind_s=0.0, built_at=0.0)

    obj._build_plan = fake_build
    p1, hit = obj._get_plan((16, 16, 77))
    assert not hit and built == [(16, 16, 77)]
    p1b, hit = obj._get_plan((16, 16, 77))
    assert hit and p1b is p1 and len(built) == 1
    obj._get_plan((24, 16, 77))
    obj._get_plan((8, 32, 77))   # 触发 LRU 淘汰最早的 (16,16,77)
    assert list(obj._plans.keys()) == [(24, 16, 77), (8, 32, 77)]
    p1c, hit = obj._get_plan((16, 16, 77))
    assert not hit and len(built) == 4


def _dummy_prelayout_obj():
    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    rng = np.random.default_rng(20261271)
    obj._weights_f16 = {
        "lin": rng.standard_normal((8, 5)).astype(np.float16),
        "conv": rng.standard_normal((6, 4, 3, 3)).astype(np.float16),
    }
    obj._f16_layouts = {}
    obj._f16_view_meta = {}
    obj._stats = {
        "prelayout_linear": 0, "prelayout_conv": 0, "prelayout_bytes": 0,
        "prelayout_s": 0.0, "prelayout_conflicts": [],
    }
    obj.log = lambda _m: None
    return obj


def _fake_prelayout_step(lin="e_lin", conv="e_conv"):
    from types import SimpleNamespace
    return SimpleNamespace(
        prewarm={
            "linear_names": [lin] if lin else [],
            "conv_names": [[conv, "nhwc"]] if conv else [],
        },
        exported_to_local=[("e_lin", "l_lin"), ("e_conv", "l_conv")],
        local_to_rel=[("l_lin", "lin"), ("l_conv", "conv")],
    )


def test_z7_f16_prelayout_views_convert_to_runtime_contiguous_layouts():
    obj = _dummy_prelayout_obj()
    orig_lin = obj._weights_f16["lin"].copy()
    orig_conv = obj._weights_f16["conv"].copy()
    before = sum(int(a.nbytes) for a in obj._weights_f16.values())
    ZeroSDXLUNet._apply_f16_prelayout(obj, [_fake_prelayout_step()])

    assert obj._f16_layouts == {"lin": "linear_f", "conv": "conv_oihw_f16"}
    assert obj._stats["prelayout_linear"] == 1
    assert obj._stats["prelayout_conv"] == 1
    assert sum(int(a.nbytes) for a in obj._weights_f16.values()) == before
    lin_v = obj._weights_f16["lin"]
    conv_v = obj._weights_f16["conv"]
    np.testing.assert_array_equal(lin_v, orig_lin)
    np.testing.assert_array_equal(conv_v, orig_conv)
    assert lin_v.flags["F_CONTIGUOUS"]
    # Z41-6：Conv 保持 OIHW C 连续（原生 f16 tiled Conv 直接消费），不再重排 OHWI
    assert conv_v.flags["C_CONTIGUOUS"]

    # f16→f32 保持布局：linear transB 后直接 C 连续；conv 保持 C 连续 OIHW
    lin32 = ZeroSDXLUNet._f16_weight_f32(obj, "lin")
    conv32 = ZeroSDXLUNet._f16_weight_f32(obj, "conv")
    assert lin32.flags["F_CONTIGUOUS"]
    assert np.swapaxes(lin32, -2, -1).flags["C_CONTIGUOUS"]
    assert np.array_equal(lin32, orig_lin.astype(np.float32))
    assert conv32.flags["C_CONTIGUOUS"]
    assert np.array_equal(conv32, orig_conv.astype(np.float32))

    # 幂等 + 冲突记录：同一布局不重复计数，新需求不同布局只记冲突不改视图
    ZeroSDXLUNet._apply_f16_prelayout(obj, [_fake_prelayout_step()])
    assert obj._stats["prelayout_linear"] == 1
    assert obj._stats["prelayout_conv"] == 1
    ZeroSDXLUNet._apply_f16_prelayout(
        obj, [_fake_prelayout_step(lin=None, conv=None)])
    assert obj._stats["prelayout_conflicts"] == []


def test_z7_runtime_keeps_prelaid_f32_views_zero_copy():
    from npux.zero_runtime import ZeroCompileRuntime

    obj = _dummy_prelayout_obj()
    ZeroSDXLUNet._apply_f16_prelayout(obj, [_fake_prelayout_step()])
    lin32 = ZeroSDXLUNet._f16_weight_f32(obj, "lin")
    conv32 = ZeroSDXLUNet._f16_weight_f32(obj, "conv")
    rt = ZeroCompileRuntime.__new__(ZeroCompileRuntime)

    # f32 权重不再被 _weight_f32_cached 强制转 C，保留预排版视图
    assert ZeroCompileRuntime._weight_f32_cached(rt, lin32) is lin32
    assert ZeroCompileRuntime._weight_f32_cached(rt, conv32) is conv32
    # 线性层 Gemm transB 交换后直接 C 连续（_linear 不触发重排缓存）
    lin_t = np.swapaxes(lin32, -2, -1)
    assert lin_t.flags["C_CONTIGUOUS"]
    assert np.ascontiguousarray(lin_t) is lin_t
    # Conv OIHW→(K,O) 的普通 f32 回退仍得到 C 连续权重且数值正确
    # （Z41-6 起预排版 Conv 为 OIHW，不再提供 OHWI 零拷贝视图）。
    wk = ZeroCompileRuntime._conv_weight_ohwi(rt, conv32)
    assert wk.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(wk, np.ascontiguousarray(
        obj._weights_f16["conv"].astype(np.float32).transpose(2, 3, 1, 0)
    ).reshape(3 * 3 * 4, 6))


def test_z18_f32_arena_dual_buffer_reuses_and_matches_copy_path():
    """Z18：f16→f32 双缓冲 arena 复用、64B 对齐、双槽互不重叠且数值一致。"""
    from types import SimpleNamespace
    from npux.diffusion.zero_sdxl_unet import _F32ArenaSlot

    obj = _dummy_prelayout_obj()
    ZeroSDXLUNet._apply_f16_prelayout(obj, [_fake_prelayout_step()])
    step = SimpleNamespace(
        chunk=SimpleNamespace(local_names=["l_lin", "l_conv"]),
        local_to_rel=[("l_lin", "lin"), ("l_conv", "conv")],
    )
    ref = {
        local: ZeroSDXLUNet._f16_weight_f32(obj, rel).copy()
        for local, rel in step.local_to_rel
    }
    need = ZeroSDXLUNet._f16_step_arena_elems(obj, step)
    assert need > 0
    slots = (_F32ArenaSlot(), _F32ArenaSlot())
    out0 = ZeroSDXLUNet._f16_locals_for_step(obj, step, slots[0])
    out1 = ZeroSDXLUNet._f16_locals_for_step(obj, step, slots[1])
    for local in ("l_lin", "l_conv"):
        a0, a1 = out0[local], out1[local]
        assert np.array_equal(a0, ref[local])
        assert np.array_equal(a1, ref[local])
        assert np.shares_memory(a0, slots[0].buf)
        assert np.shares_memory(a1, slots[1].buf)
        assert int(a0.ctypes.data) % 64 == 0
        assert int(a1.ctypes.data) % 64 == 0
        assert not np.shares_memory(a0, a1)
    # 再次 begin 复用同一底层缓冲区（稳态不再分配新 np.empty）。
    buf0 = slots[0].buf
    obj._weights_f16["lin"][:] = 1.5
    again = ZeroSDXLUNet._f16_locals_for_step(obj, step, slots[0])
    assert slots[0].buf is buf0
    assert np.array_equal(again["l_lin"], ref["l_lin"]) is False  # 已按新权重重算
    assert np.all(again["l_lin"] == 1.5)
    # 无 arena 路径保持原行为。
    plain = ZeroSDXLUNet._f16_locals_for_step(obj, step)
    assert np.all(plain["l_lin"] == 1.5)


def test_bf16_software_simulated_weights_round_to_bf16_then_f16():
    import torch

    class FakeF:
        def get_tensor(self, full):
            return torch.tensor([[1.00390625, 0.12345678, 2.0 ** -13]],
                                dtype=torch.float16)

    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj.weight_mode = "bf16"
    obj._loras = None
    f = FakeF()
    w = ZeroSDXLUNet._weight_f16(obj, "lin.weight", f)
    ref = f.get_tensor("lin.weight").float().to(torch.bfloat16).to(torch.float16).numpy()
    assert w.dtype == np.float16
    np.testing.assert_array_equal(w, ref)
    # f16 原生模式不额外舍入
    obj.weight_mode = "f16"
    wf = ZeroSDXLUNet._weight_f16(obj, "lin.weight", f)
    np.testing.assert_array_equal(wf, f.get_tensor("lin.weight").numpy())


def test_conv_3x3_weights_spatially_transposed_for_transposed_latent_space():
    """内部 H/W 互换运行空间要求 3×3 卷积核空间两维同样转置（与 legacy transpose=True 一致）。"""
    import torch

    class FakeF:
        def get_tensor(self, full):
            if full.endswith("conv3.weight"):
                return torch.arange(2 * 3 * 3 * 3, dtype=torch.float32).reshape(2, 3, 3, 3).to(torch.float16)
            if full.endswith("conv1.weight"):
                return torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3, 1, 1).to(torch.float16)
            return torch.arange(6, dtype=torch.float32).reshape(2, 3).to(torch.float16)

    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj._loras = None
    f = FakeF()
    w3 = ZeroSDXLUNet._weight_f16(obj, "conv3.weight", f)
    w1 = ZeroSDXLUNet._weight_f16(obj, "conv1.weight", f)
    lin = ZeroSDXLUNet._weight_f16(obj, "lin.weight", f)
    np.testing.assert_array_equal(w3, f.get_tensor("conv3.weight").numpy().transpose(0, 1, 3, 2))
    np.testing.assert_array_equal(w1, f.get_tensor("conv1.weight").numpy())
    np.testing.assert_array_equal(lin, f.get_tensor("lin.weight").numpy())


def test_geglu_eps_constants_match_comfyui_sdxl():
    from npux.diffusion.zero_sdxl_unet import EPS_GN_RES, EPS_GN_TF, EPS_LN
    assert EPS_GN_RES == 1e-5   # ResBlock / out: nn.GroupNorm 默认
    assert EPS_GN_TF == 1e-6    # SpatialTransformer.norm 显式
    assert EPS_LN == 1e-5


def test_f32_build_fallback_accepts_f16_numpy_weights():
    import torch
    from types import SimpleNamespace

    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj.weight_mode = "f32"
    obj._weights_f32 = {}
    src = np.arange(6, dtype=np.float16).reshape(2, 3)
    obj._weight_f16 = lambda _rel, _f: src

    spec = SimpleNamespace(local_names=("w",), pairs=(("w", "w"),))
    out = ZeroSDXLUNet._local_weights_for_build(obj, spec, f=object())
    assert "w" in out and torch.is_tensor(out["w"])
    assert out["w"].dtype == torch.float32
    np.testing.assert_array_equal(out["w"].numpy(), src.astype(np.float32))


def test_z9_f16_export_stub_weights_match_shapes_and_skip_conversion():
    """Z9-5：f16 建图 for_export=True 只构造同形状 f32 占位参数，不做 f16 数值转换。"""
    import torch
    from types import SimpleNamespace

    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj.weight_mode = "f16"
    obj._weights_f16 = {
        "w": np.arange(6, dtype=np.float16).reshape(2, 3),
        "b": np.ones(3, dtype=np.float16),
    }
    spec = SimpleNamespace(
        local_names=("lw", "lb"),
        pairs=(("lw", "w"), ("lb", "b")),
    )
    out = ZeroSDXLUNet._local_weights_for_build(obj, spec, for_export=True)
    assert set(out) == {"lw", "lb"}
    assert out["lw"].dtype == torch.float32 and tuple(out["lw"].shape) == (2, 3)
    assert out["lb"].dtype == torch.float32 and tuple(out["lb"].shape) == (3,)
    assert not bool(out["lw"].any()) and not bool(out["lb"].any())
    # 非建图路径仍返回实际数值，供参考/测试使用。
    real = ZeroSDXLUNet._local_weights_for_build(obj, spec)
    np.testing.assert_array_equal(real["lw"].numpy(), np.arange(6).reshape(2, 3))
    np.testing.assert_array_equal(real["lb"].numpy(), np.ones(3))


def test_z7_f16_prefetch_serial_and_parallel_produce_same_result_and_clear_each_step():
    from types import SimpleNamespace

    class FakeGraph:
        def __init__(self, key):
            self.weights = {key: np.zeros(0, np.float32)}

    class FakeCG:
        def __init__(self, key):
            self.inputs = ("x",)
            self.graph = FakeGraph(key)

        def run(self, feeds):
            return {"y": feeds["x"] + float(self.graph.weights[next(iter(self.graph.weights))].sum())}

    class FakeZR:
        def __init__(self):
            self.cleared = 0

        def clear_weight_cache(self):
            self.cleared += 1

    def run_with(prefetch):
        obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
        obj.weight_mode = "f16"
        obj.prefetch = prefetch
        obj._weights_f16 = {
            "r0": np.array([1.0, 2.0], dtype=np.float16),
            "r1": np.array([3.0], dtype=np.float16),
        }
        obj._f16_view_meta = {}
        obj._placeholder = np.zeros(0, np.float32)
        obj._zr = FakeZR()
        obj._stats = {}
        steps = []
        for i in range(2):
            step = _PlanStep(
                chunk=SimpleNamespace(name=f"c{i}", local_names=("w",)),
                cg=FakeCG(f"e{i}"), cg_inputs=("x",), source_names=("x",),
                out_slot="x", save_residual=False, push_skip=False,
                exported_to_local=((f"e{i}", "w"),),
                local_to_rel=(("w", f"r{i}"),),
                out_name="y", input_shapes=[[1, 1]], output_shape=[1, 1],
                export_s=0.0, bind_s=0.0, prewarm=None,
            )
            steps.append(step)
        plan = _ShapePlan(key=(16, 16, 77), steps=steps, build_s=0.0,
                          export_s=0.0, bind_s=0.0, built_at=0.0)
        xp = np.zeros((1, 4, 16, 16), np.float32)
        out = ZeroSDXLUNet._exec_plan(
            obj, plan, xp, np.zeros((1, 1280), np.float32),
            np.zeros((1, 77, 2048), np.float32), zero=True)
        # 权重只有 2 维形状 (2,) 等，其 sum 与位置无关；仅验证流程与清理
        assert obj._zr.cleared == 2
        assert all(step.cg.graph.weights[f"e{i}"] is obj._placeholder
                   for i, step in enumerate(steps))
        return float(np.asarray(out).reshape(-1)[0])

    assert run_with(True) == run_with(False)


def test_z30_prefix_stop_index_resolver_and_partial_exec():
    from types import SimpleNamespace
    from npux.diffusion.zero_sdxl_unet import (
        _resolve_prefix_stop_index, build_sdxl_topology, _PlanStep, _ShapePlan,
    )

    topo = build_sdxl_topology()
    steps = [SimpleNamespace(chunk=SimpleNamespace(name=t.spec.name)) for t in topo]
    assert _resolve_prefix_stop_index(steps, "input") == (28, "input")
    assert _resolve_prefix_stop_index(steps, "mid") == (37, "middle")
    assert _resolve_prefix_stop_index(steps, "middle") == (37, "middle")
    assert _resolve_prefix_stop_index(steps, "out0") == (45, "output_blocks.0")
    assert _resolve_prefix_stop_index(steps, "output_blocks.1") == (
        53, "output_blocks.1")
    assert _resolve_prefix_stop_index(steps, "out8") == (78, "output_blocks.8")
    topo_names = [t.spec.name for t in topo]
    for k in (0, 3, 4, 5, 7, 8):
        want_idx = max(i for i, n in enumerate(topo_names)
                       if n.startswith(f"input_blocks.{k}."))
        assert _resolve_prefix_stop_index(
            steps, f"input_blocks.{k}") == (want_idx, f"input_blocks.{k}")
    assert _resolve_prefix_stop_index(steps, "input_blocks.8")[0] == \
        _resolve_prefix_stop_index(steps, "input")[0]
    for bad in ("out9", "nope", "output_blocks.x", "middle_block.0.res",
                "input_blocks.9", "input_blocks.x"):
        with pytest.raises(ValueError):
            _resolve_prefix_stop_index(steps, bad)

    class FakeGraph:
        weights = {}

    class FakeCG:
        def __init__(self, tag):
            self.tag = tag
            self.graph = FakeGraph()
            self.calls = 0

        def run(self, feeds, **kw):
            self.calls += 1
            if self.tag == "boom":
                raise AssertionError("stop_index 之后的分块不应执行")
            return {"y": feeds["x"] + float(self.tag)}

    cgs = [FakeCG(1.0), FakeCG(2.0), FakeCG(4.0), FakeCG("boom")]
    names = ["input_blocks.0.conv_in", "input_blocks.1.res", "middle_block.0.res",
             "output_blocks.0.res"]
    plan_steps = []
    for i, (cg, name) in enumerate(zip(cgs, names)):
        plan_steps.append(_PlanStep(
            chunk=SimpleNamespace(name=name, local_names=()),
            cg=cg, cg_inputs=("x",), source_names=("x",),
            out_slot="x", save_residual=False, push_skip=(i < 2),
            exported_to_local=(), local_to_rel=(), out_name="y",
            input_shapes=[[1, 4, 16, 16]], output_shape=[1, 4, 16, 16],
            export_s=0.0, bind_s=0.0, prewarm=None))
    plan = _ShapePlan(key=(16, 16, 77), steps=plan_steps, build_s=0.0,
                      export_s=0.0, bind_s=0.0, built_at=0.0)
    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj.weight_mode = "f32"
    obj.bf16_activation_rounding = False
    obj.prefetch = False
    obj._zr = None
    xp = np.zeros((1, 4, 16, 16), np.float32)
    temb = np.zeros((1, 1280), np.float32)
    ctx = np.zeros((1, 77, 2048), np.float32)
    h, skips = ZeroSDXLUNet._exec_plan(
        obj, plan, xp, temb, ctx, zero=True, stop_index=2)
    assert float(h.reshape(-1)[0]) == 7.0
    assert [float(s.reshape(-1)[0]) for s in skips] == [1.0, 3.0]
    assert [cg.calls for cg in cgs] == [1, 1, 1, 0]


def test_z30_forward_prefix_padded_reuses_plan_and_updates_stats():
    import threading
    from npux.diffusion.zero_sdxl_unet import _ShapePlan

    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj._lock = threading.RLock()
    obj._plans = {}
    obj.max_plans = 2
    obj._stats = {
        "plan_cache_hits": 0, "prefix_calls": 0, "last_prefix_s": 0.0,
        "total_prefix_s": 0.0, "last_prefix_stage": "",
    }
    obj.log = lambda _m: None
    calls = []

    class FakePlan(_ShapePlan):
        pass

    from types import SimpleNamespace
    steps = [SimpleNamespace(chunk=SimpleNamespace(name=n)) for n in (
        "input_blocks.0.conv_in", "middle_block.0.res", "output_blocks.0.res")]
    plan = _ShapePlan(key=(16, 16, 77), steps=steps, build_s=0.0,
                      export_s=0.0, bind_s=0.0, built_at=0.0)
    obj._get_plan = lambda key: (plan, True)

    def fake_exec(p, xp, temb, context, *, zero, stop_index=None):
        calls.append(stop_index)
        return (np.zeros((1, 4, 16, 16), np.float32),
                [np.ones((1, 1, 1, 1), np.float32)])

    obj._exec_plan = fake_exec

    h, skips = ZeroSDXLUNet.forward_prefix_padded(
        obj, np.zeros((1, 4, 16, 16), np.float32),
        np.zeros((1, 1280), np.float32), np.zeros((1, 77, 2048), np.float32),
        stop_after="out0")
    assert calls == [2]
    assert h.shape == (1, 4, 16, 16) and len(skips) == 1
    assert obj._stats["prefix_calls"] == 1
    assert obj._stats["plan_cache_hits"] == 1
    assert obj._stats["last_prefix_stage"] == "output_blocks.0"
    with pytest.raises(ValueError, match="8 的倍数"):
        ZeroSDXLUNet.forward_prefix_padded(
            obj, np.zeros((1, 4, 15, 21), np.float32),
            np.zeros((1, 1280), np.float32),
            np.zeros((1, 77, 2048), np.float32))


def test_z33_prefix_plan_only_builds_prefix_and_reuses_cache():
    """Z33：hybrid 前缀只建到停止边界的少量分块，命中缓存不重建。"""
    from collections import OrderedDict
    from types import SimpleNamespace

    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj._prefix_plans = OrderedDict()
    obj._plans = {}
    obj.max_plans = 2
    obj.weight_mode = "bf16"
    obj.log = lambda _m: None
    obj._stats = {"prefix_plans_built": 0}
    obj._topo = build_sdxl_topology()
    builds = []

    def fake_build(key, stop_index=None):
        builds.append((key, stop_index))
        steps = [SimpleNamespace(chunk=SimpleNamespace(name=it.spec.name))
                 for it in obj._topo[:int(stop_index) + 1]]
        return _ShapePlan(key=key, steps=steps, build_s=0.0, export_s=0.0,
                          bind_s=0.0, built_at=0.0)

    obj._build_plan = fake_build
    key = (136, 240, 77)
    assert obj._resolve_topo_stop("input_blocks.3") == (3, "input_blocks.3")
    plan, hit, stop_index, canonical = obj._get_prefix_plan(key, "input_blocks.3")
    assert hit is False and stop_index == 3 and canonical == "input_blocks.3"
    assert builds == [(key, 3)]
    assert len(plan.steps) == 4 and plan.steps[-1].chunk.name == \
        "input_blocks.3.down"
    plan2, hit2, stop2, canon2 = obj._get_prefix_plan(key, "input_blocks.3")
    assert hit2 is True and plan2 is plan and stop2 == 3
    assert canon2 == "input_blocks.3" and builds == [(key, 3)]

    # 不同边界是独立前缀计划；LRU 上限沿用 max_plans
    obj._get_prefix_plan(key, "middle")
    obj._get_prefix_plan(key, "out0")
    assert builds == [(key, 3), (key, 37), (key, 45)]
    assert len(obj._prefix_plans) == 2
    # 已有完整计划时直接截断复用，不再建前缀计划
    full_steps = [SimpleNamespace(chunk=SimpleNamespace(name=it.spec.name))
                  for it in obj._topo]
    full = _ShapePlan(key=key, steps=full_steps, build_s=0.0, export_s=0.0,
                      bind_s=0.0, built_at=0.0)
    obj._plans[key] = full
    got, hit3, stop3, canon3 = obj._get_prefix_plan(key, "input")
    assert hit3 is True and got is full and stop3 == 28 and canon3 == "input"
    assert len(builds) == 3


def test_z33_load_f16_all_loads_prefix_subset_then_fills_missing(tmp_path):
    """Z33：前缀只载入前缀权重，LoRA 保留；后续全量加载补齐并释放 LoRA。"""
    import torch
    from types import SimpleNamespace
    from safetensors.torch import save_file
    from npux.diffusion.zero_sdxl_unet import PREFIX

    p = tmp_path / "tiny_prefix.safetensors"
    save_file({
        PREFIX + "a.weight": torch.zeros(1),
        PREFIX + "b.weight": torch.zeros(1),
        PREFIX + "c.weight": torch.zeros(1),
    }, str(p))
    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj.ckpt_path = str(p)
    obj._weights_f16 = {}
    obj._loras = object()
    obj._topo = [
        SimpleNamespace(spec=SimpleNamespace(pairs=[("a", "a.weight"), ("b", "b.weight")])),
        SimpleNamespace(spec=SimpleNamespace(pairs=[("b", "b.weight"), ("c", "c.weight")])),
    ]
    loaded = []
    obj._weight_f16 = lambda rel, f: (loaded.append(rel), np.zeros((1,), np.float32))[1]
    obj.log = lambda _m: None
    obj._load_f16_all(items=obj._topo[:1])
    assert loaded == ["a.weight", "b.weight"]
    assert set(obj._weights_f16) == {"a.weight", "b.weight"}
    assert obj._loras is not None
    loaded.clear()
    obj._load_f16_all()
    assert loaded == ["c.weight"]
    assert set(obj._weights_f16) == {"a.weight", "b.weight", "c.weight"}
    assert obj._loras is None


def test_z33_build_plan_prefix_stop_compiles_only_prefix_items(tmp_path):
    """Z33：_build_plan(stop_index) 只模拟/编译前缀块，不要求 skip 栈清空。"""
    import torch
    from types import SimpleNamespace
    from safetensors.torch import save_file

    p = tmp_path / "empty.safetensors"
    save_file({"dummy": torch.zeros(1)}, str(p))
    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj.weight_mode = "f32"
    obj._weights_f32 = {}
    obj.ckpt_path = str(p)
    obj._topo = []
    for name in ("input_blocks.0.conv_in", "input_blocks.1.res",
                 "input_blocks.2.res", "input_blocks.3.down",
                 "input_blocks.4.res", "input_blocks.5.res"):
        obj._topo.append(SimpleNamespace(
            spec=SimpleNamespace(name=name),
            push_skip=(name != "input_blocks.0.conv_in"),
        ))
    obj._stats = {"plans_built": 0, "prefix_plans_built": 0, "chunks_built": 0,
                  "last_build_s": 0.0, "total_build_s": 0.0}
    obj._ctx_shape = None
    obj.log = lambda _m: None
    compiled = []

    def fake_simulate(item, cur_shape, skips_shapes, residual_shape):
        return {"x": cur_shape}, cur_shape, None

    def fake_compile(item, arg_shapes, out_shape, f=None):
        compiled.append(item.spec.name)
        return _PlanStep(
            chunk=item.spec, cg=SimpleNamespace(graph=SimpleNamespace(weights={})),
            cg_inputs=("x",), source_names=("x",), out_slot="x",
            save_residual=False, push_skip=item.push_skip,
            exported_to_local=(), local_to_rel=(), out_name="y",
            input_shapes=[list(out_shape)], output_shape=list(out_shape),
            export_s=0.0, bind_s=0.0, prewarm=None,
        )

    obj._simulate_shape = fake_simulate
    obj._compile_step = fake_compile
    plan = obj._build_plan((136, 240, 77), stop_index=3)
    assert compiled == [it.spec.name for it in obj._topo[:4]]
    assert len(plan.steps) == 4
    assert obj._stats["prefix_plans_built"] == 1
    assert obj._stats["chunks_built"] == 4


def _load_plugin_runtime():
    pdir = os.path.join(ROOT, "comfy_plugin", "ComfyUI-NPUX")
    if pdir not in sys.path:
        sys.path.insert(0, pdir)
    path = os.path.join(pdir, "npux_plugin_runtime.py")
    spec = importlib.util.spec_from_file_location("npux_plugin_runtime_z6test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plugin_config_zero_backend_defaults_and_validation(tmp_path):
    npr = _load_plugin_runtime()

    base = {
        "enabled": True,
        "project_root": str(tmp_path),
        "checkpoint": str(tmp_path / "model.safetensors"),
        "index": str(tmp_path / "index.json"),
        "loras": [],
    }
    p = tmp_path / "legacy.json"
    p.write_text(json.dumps(base), encoding="utf-8")
    cfg = npr.load_config(str(p))
    assert cfg["npu_unet_backend"] == "legacy"
    assert cfg["zero_unet_weight_mode"] == "f16"
    assert cfg["zero_attn_chunk_tokens"] == 1024
    assert cfg["zero_hybrid_stop_after"] == "input_blocks.3"
    assert cfg["zero_hybrid_first_stop_after"] == ""
    assert cfg["hybrid_vae_backend"] == "gpu"
    assert cfg["hybrid_clip_backend"] == "gpu"

    p_clip_gpu = tmp_path / "gpu_clip.json"
    p_clip_gpu.write_text(json.dumps({**base, "hybrid_clip_backend": "XPU"}), encoding="utf-8")
    assert npr.load_config(str(p_clip_gpu))["hybrid_clip_backend"] == "gpu"
    p_clip_npu = tmp_path / "npu_clip.json"
    p_clip_npu.write_text(json.dumps({**base, "hybrid_clip_backend": "npu"}), encoding="utf-8")
    assert npr.load_config(str(p_clip_npu))["hybrid_clip_backend"] == "npu"
    p_clip_bad = tmp_path / "bad_clip.json"
    p_clip_bad.write_text(json.dumps({**base, "hybrid_clip_backend": "tpu"}), encoding="utf-8")
    try:
        npr.load_config(str(p_clip_bad))
    except ValueError as exc:
        assert "hybrid_clip_backend" in str(exc)
    else:
        raise AssertionError("非法 hybrid_clip_backend 应报错")

    p3 = tmp_path / "gpu_vae.json"
    p3.write_text(json.dumps({**base, "hybrid_vae_backend": "XPU"}), encoding="utf-8")
    assert npr.load_config(str(p3))["hybrid_vae_backend"] == "gpu"
    p3n = tmp_path / "npu_vae.json"
    p3n.write_text(json.dumps({**base, "hybrid_vae_backend": "npu"}), encoding="utf-8")
    assert npr.load_config(str(p3n))["hybrid_vae_backend"] == "npu"
    p4 = tmp_path / "bad_vae.json"
    p4.write_text(json.dumps({**base, "hybrid_vae_backend": "tpu"}), encoding="utf-8")
    try:
        npr.load_config(str(p4))
    except ValueError as exc:
        assert "hybrid_vae_backend" in str(exc)
    else:
        raise AssertionError("非法 hybrid_vae_backend 应报错")

    p2 = tmp_path / "zero.json"
    p2.write_text(json.dumps({
        **base, "npu_unet_backend": "ZERO", "zero_unet_weight_mode": "F32",
    }), encoding="utf-8")
    cfg2 = npr.load_config(str(p2))
    assert cfg2["npu_unet_backend"] == "zero"
    assert cfg2["zero_unet_weight_mode"] == "f32"

    p5 = tmp_path / "bad_chunk.json"
    p5.write_text(json.dumps({**base, "zero_attn_chunk_tokens": -1}),
                  encoding="utf-8")
    with pytest.raises(ValueError, match="zero_attn_chunk_tokens"):
        npr.load_config(str(p5))
    p6 = tmp_path / "ok_chunk.json"
    p6.write_text(json.dumps({**base, "zero_attn_chunk_tokens": "512"}),
                  encoding="utf-8")
    assert npr.load_config(str(p6))["zero_attn_chunk_tokens"] == 512

    p3 = tmp_path / "bad.json"
    p3.write_text(json.dumps({**base, "npu_unet_backend": "vcl"}), encoding="utf-8")
    with pytest.raises(ValueError, match="npu_unet_backend"):
        npr.load_config(str(p3))
    p4 = tmp_path / "bf16.json"
    p4.write_text(json.dumps({**base, "npu_unet_backend": "zero",
                              "zero_unet_weight_mode": "bf16"}), encoding="utf-8")
    assert npr.load_config(str(p4))["zero_unet_weight_mode"] == "bf16"
    p4b = tmp_path / "bad_mode.json"
    p4b.write_text(json.dumps({**base, "npu_unet_backend": "zero",
                               "zero_unet_weight_mode": "fp8"}), encoding="utf-8")
    with pytest.raises(ValueError, match="zero_unet_weight_mode"):
        npr.load_config(str(p4b))


def test_plugin_same_ckpt_path_detects_same_file_aliases(tmp_path):
    npr = _load_plugin_runtime()
    p = tmp_path / "model.safetensors"
    p.write_text("x", encoding="utf-8")
    q = tmp_path / "other.safetensors"
    q.write_text("x", encoding="utf-8")
    # 同一文件经相对/盘符/大小写或 . 片段改写不应误触发共享池重灌
    alias = str(tmp_path / "." / "model.safetensors")
    assert npr._same_ckpt_path(str(p), alias)
    assert npr._same_ckpt_path(str(p), str(p))
    assert not npr._same_ckpt_path(str(p), str(q))
    assert not npr._same_ckpt_path(str(p), "")
    assert not npr._same_ckpt_path(str(p), str(tmp_path / "missing.safetensors"))


def test_plugin_zero_only_prestartup_skips_legacy_pool(tmp_path, monkeypatch):
    import types

    npr = _load_plugin_runtime()
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"x")
    cfg_path = tmp_path / "zero.json"
    cfg_path.write_text(json.dumps({
        "enabled": True,
        "project_root": str(tmp_path),
        "checkpoint": str(ckpt),
        # zero-only 不应要求 legacy index 文件存在
        "index": str(tmp_path / "missing_index.json"),
        "loras": [],
        "npu_unet_backend": "zero",
        "zero_unet_weight_mode": "bf16",
        "zero_attn_chunk_tokens": 512,
        "log_file": str(tmp_path / "plugin.log"),
    }), encoding="utf-8")
    monkeypatch.setenv("NPUX_PLUGIN_CONFIG", str(cfg_path))
    monkeypatch.setattr(npr, "_load_te_le", lambda p: ("fake-te", "fake-le"))
    created = {}

    class FakeZero:
        def __init__(self, ckpt_path, loras=None, weight_mode="f16",
                     attn_chunk_tokens=1024, runtime=None, log=None):
            created.update(ckpt=ckpt_path, loras=loras, weight_mode=weight_mode,
                           attn_chunk_tokens=attn_chunk_tokens, runtime=runtime)
            self._loras = {"w": 1}
            self.closed = False

        def close(self):
            self.closed = True

    class FakeRuntime:
        pass

    fake_mod = types.ModuleType("npux.diffusion.zero_sdxl_unet")
    fake_mod.ZeroSDXLUNet = FakeZero
    fake_zero_mod = types.ModuleType("npux.zero")
    fake_zero_mod.Runtime = FakeRuntime
    monkeypatch.setitem(sys.modules, "npux.diffusion.zero_sdxl_unet", fake_mod)
    monkeypatch.setitem(sys.modules, "npux.zero", fake_zero_mod)

    st = npr.init_runtime_from_config()
    assert st["ready"] is True and st["error"] is None
    assert st["rt"] is None and st["thin"] is None and st["pack"] is None
    assert st["pool_bytes"] == 0 and st["resident_count"] == 0
    assert st["zero_unet_backend"] == "zero"
    assert isinstance(st["zero_unet"], FakeZero)
    assert isinstance(st["zero_runtime"], FakeRuntime)
    assert st["te"] == "fake-te" and st["le"] == "fake-le"
    assert created["ckpt"] == str(ckpt)
    assert created["loras"] is None and created["weight_mode"] == "bf16"
    assert created["attn_chunk_tokens"] == 512
    assert created["runtime"] is st["zero_runtime"]


def test_plugin_zero_only_hot_switch_rebuilds_zero_without_pool(
        tmp_path, monkeypatch):
    import types
    from npux.hot_switch import HotSwitchState

    npr = _load_plugin_runtime()
    old_zero = types.SimpleNamespace(closed=False, close=lambda: setattr(
        old_zero, "closed", True))
    fake_driver = object()
    built = []

    class FakeZero:
        def __init__(self, ckpt_path, **kwargs):
            built.append((ckpt_path, kwargs))
            self.closed = False

        def close(self):
            self.closed = True

    fake_mod = types.ModuleType("npux.diffusion.zero_sdxl_unet")
    fake_mod.ZeroSDXLUNet = FakeZero
    monkeypatch.setitem(sys.modules, "npux.diffusion.zero_sdxl_unet", fake_mod)
    refreshed = []
    monkeypatch.setattr(npr, "_refresh_te_le", lambda p: refreshed.append(p))
    old_path = tmp_path / "old.safetensors"
    new_path = tmp_path / "new.safetensors"
    old_path.write_bytes(b"old")
    new_path.write_bytes(b"new")
    npr._STATE.update({
        "config": {
            "npu_unet_backend": "zero", "zero_unet_weight_mode": "bf16",
            "zero_attn_chunk_tokens": 512, "loras": [],
        },
        "rt": None,
        "zero_unet": old_zero,
        "zero_runtime": fake_driver,
        "active_ckpt": str(old_path),
        "pool_generation": 1,
        "switch_count": 0,
        "pool_fill_s": None,
        "switch_state": HotSwitchState(active_path=str(old_path)),
    })
    logs = []
    npr._hot_switch_pool(str(new_path), logs.append)

    assert built and built[0][0] == str(new_path)
    assert built[0][1]["weight_mode"] == "bf16"
    assert built[0][1]["attn_chunk_tokens"] == 512
    assert built[0][1]["runtime"] is fake_driver
    assert refreshed == [str(new_path)]
    assert isinstance(npr._STATE["zero_unet"], FakeZero)
    assert old_zero.closed is True
    assert npr._STATE["active_ckpt"] == str(new_path)
    assert npr._STATE["pool_generation"] == 2
    assert npr._STATE["switch_count"] == 1
    assert npr._STATE["switch_state"].active_path == str(new_path)
    assert any("zero-only" in m for m in logs)


def test_plugin_zero_only_native_loader_applies_unet_lora_only(
        tmp_path, monkeypatch):
    import types
    npr = _load_plugin_runtime()
    calls = {}

    class FakeClip:
        _npux_ckpt_path = None

    class FakeVae:
        _npux_ckpt_path = None

    fake_sd = types.ModuleType("comfy.sd")

    def fake_load_ckpt(path, **kwargs):
        calls["ckpt"] = (path, kwargs)
        return object(), FakeClip(), FakeVae(), None

    def fake_load_lora(model, clip, lora, sm, sc):
        calls["lora"] = (model, clip, lora, sm, sc)
        return "patched-model", clip

    fake_sd.load_checkpoint_guess_config = fake_load_ckpt
    fake_sd.load_lora_for_models = fake_load_lora
    fake_utils = types.ModuleType("comfy.utils")
    fake_utils.load_torch_file = lambda p, safe_load=True: "fake-lora"
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.sd = fake_sd
    fake_comfy.utils = fake_utils
    fake_fp = types.ModuleType("folder_paths")
    fake_fp.get_folder_paths = lambda kind: [str(tmp_path)]
    for name, mod in {
        "comfy": fake_comfy, "comfy.sd": fake_sd, "comfy.utils": fake_utils,
        "folder_paths": fake_fp,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    ckpt = tmp_path / "model.safetensors"
    lora = tmp_path / "x.safetensors"
    logs = []
    patcher, clip, vae, info = npr._load_native_model_bundle(
        str(ckpt), {"loras": [(str(lora), 0.8)]}, logs.append)

    assert patcher == "patched-model"
    assert calls["lora"] == (calls["lora"][0], calls["lora"][1],
                             "fake-lora", 0.8, 0.0)
    assert calls["ckpt"][0] == str(ckpt)
    assert calls["ckpt"][1]["output_vae"] is True
    assert calls["ckpt"][1]["output_clip"] is True
    assert clip._npux_ckpt_path == str(ckpt)
    assert vae._npux_ckpt_path == str(ckpt)
    assert info["backend"] == "zero-native-gpu"
    assert info["loras_applied"] == 1
    assert any("原生 GPU MODEL+CLIP+VAE" in m for m in logs)


def test_plugin_zero_eps_helper_any_shape_and_shape_check():
    npr = _load_plugin_runtime()

    class FakeZero:
        def __init__(self):
            self.calls = []

        def forward(self, xc, emb, ctx):
            self.calls.append((tuple(xc.shape), tuple(emb.shape), tuple(ctx.shape)))
            return np.arange(xc.shape[2] * xc.shape[3], dtype=np.float32).reshape(
                1, 1, xc.shape[2], xc.shape[3]).repeat(4, axis=1)

    fz = FakeZero()
    xc = np.zeros((1, 4, 15, 21), dtype=np.float32)  # 非 8 倍数、非方图
    eps = npr._zero_unet_eps(fz, xc, np.zeros((1, 1280), np.float32),
                            np.zeros((1, 77, 2048), np.float32), 15, 21)
    assert fz.calls == [((1, 4, 15, 21), (1, 1280), (1, 77, 2048))]
    assert tuple(eps.shape) == (1, 4, 15, 21)

    class BadZero:
        def forward(self, xc, emb, ctx):
            return np.zeros((1, 4, 16, 16), dtype=np.float32)

    with pytest.raises(RuntimeError, match="eps shape"):
        npr._zero_unet_eps(BadZero(), xc, np.zeros((1, 1280), np.float32),
                           np.zeros((1, 77, 2048), np.float32), 15, 21)


def test_plugin_make_npu_hook_zero_backend_hybrid_prefix_and_gpu_suffix(
        tmp_path, monkeypatch):
    import threading
    import types
    import torch

    npr = _load_plugin_runtime()

    class FakeZero:
        def __init__(self):
            self.calls = []

        def forward(self, xc, emb, ctx):
            self.calls.append(("forward", tuple(xc.shape), tuple(emb.shape),
                               tuple(ctx.shape)))
            # 用常数 eps=1 校验 hook 的 den_pos/x 归一化链路
            return np.ones_like(xc, dtype=np.float32)

        def forward_prefix_padded(self, xp, emb, ctx, stop_after="mid"):
            self.calls.append(("prefix", tuple(xp.shape), tuple(emb.shape),
                               tuple(ctx.shape), stop_after))
            assert xp.shape == (1, 4, 24, 16)  # (W_pad=24, H_pad=16)
            h = np.full((1, 4, 24, 16), 0.25, dtype=np.float32)
            hs = [np.full((1, 1, 1, 1), float(i), dtype=np.float32)
                  for i in range(9)]
            return h, hs

    class FakeEmb:
        def __call__(self, t):
            return torch.zeros((1, 1280), dtype=torch.float32)

    class FakeMS:
        def timestep(self, s):
            return s * 1000.0

    class FakeConds:
        def __init__(self):
            self.cond = torch.zeros((1, 77, 2048), dtype=torch.float32)

    class FakeY:
        def __init__(self):
            self.cond = torch.zeros((1, 2816), dtype=torch.float32)

    fake_zero = FakeZero()
    cfg = {
        "npu_unet_backend": "zero",
        "hybrid_positive": True,
        "zero_hybrid_stop_after": "mid",
        "zero_hybrid_first_stop_after": "",
        "latent_height": 240,
        "latent_width": 135,
        "log_file": str(tmp_path / "plugin.log"),
    }
    npr._STATE.update({
        "ready": True,
        "error": None,
        "config": cfg,
        "rt": None,
        "thin": None,
        "te": FakeEmb(),
        "le": FakeEmb(),
        "zero_unet": fake_zero,
        "npu_lock": threading.Lock(),
    })

    # 造一个最小 comfy.samplers，hook 的 GPU 负向分支走它
    comfy = types.ModuleType("comfy")
    samplers = types.ModuleType("comfy.samplers")
    gpu_calls = []

    def fake_calc(model, conds, x, sigma, mo):
        gpu_calls.append((conds, tuple(x.shape)))
        return [torch.zeros_like(x)]

    samplers.calc_cond_batch = fake_calc
    comfy.samplers = samplers
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.samplers", samplers)

    suffix_calls = []

    def fake_suffix(model_i, x, t_val, cond_pos, h_np, hs_np,
                    lat_h, lat_w, stage="middle", from_zero=False):
        suffix_calls.append((tuple(h_np.shape), len(hs_np), lat_h, lat_w, stage, from_zero))
        return torch.ones((1, 4, lat_h, lat_w), dtype=torch.float32)

    monkeypatch.setattr(npr, "_gpu_suffix_from_prefix", fake_suffix)

    logs = []
    hook = npr.make_npu_hook(parallel=True, log=logs.append)
    # zero 后端不再自动关闭 hybrid_positive：默认 mid 切分走 NPU prefix+GPU suffix
    assert not any("自动关闭 hybrid_positive" in m for m in logs)

    conds = [
        [{"model_conds": {"c_crossattn": FakeConds(), "y": FakeY()}}],
        [{"model_conds": {"c_crossattn": FakeConds(), "y": FakeY()}}],
    ]
    x = torch.full((1, 4, 15, 21), 2.0, dtype=torch.float32)  # 非配置尺寸/非方图
    sigma = torch.tensor([0.5], dtype=torch.float32)
    model = types.SimpleNamespace(model_sampling=FakeMS())
    out = hook({
        "conds": conds, "input": x, "sigma": sigma,
        "model": model, "model_options": {},
    })
    assert len(out) == 2
    assert tuple(out[0].shape) == (1, 4, 15, 21)
    assert len(fake_zero.calls) == 1
    kind, xp_shape, emb_shape, ctx_shape, stop = fake_zero.calls[0]
    assert kind == "prefix" and stop == "mid"
    assert xp_shape == (1, 4, 24, 16)
    assert emb_shape == (1, 1280) and ctx_shape == (1, 77, 2048)
    assert suffix_calls == [((1, 4, 24, 16), 9, 15, 21, "middle", True)]
    # x=2, normalized=2/sqrt(1.25), eps=1 -> den=x - eps*sigma = 1.5
    assert torch.allclose(out[0], torch.full_like(x, 1.5), atol=1e-6)
    assert any("backend=zero" in m and "GPU suffix" in m for m in logs)
    assert len(gpu_calls) == 1  # 负向 GPU 分支仍调用了一次 calc_cond_batch

    # stop_after=input 时传给 GPU 后缀的 stage 应为 input（由 GPU 补 middle_block）
    suffix_calls.clear()
    cfg["zero_hybrid_stop_after"] = "input"
    hook2 = npr.make_npu_hook(parallel=True, log=logs.append)
    out2 = hook2({
        "conds": conds, "input": x, "sigma": sigma,
        "model": model, "model_options": {},
    })
    assert tuple(out2[0].shape) == (1, 4, 15, 21)
    assert fake_zero.calls[-1][0] == "prefix"
    assert fake_zero.calls[-1][-1] == "input"
    assert suffix_calls == [((1, 4, 24, 16), 9, 15, 21, "input", True)]

    # 更细切分点 input_blocks.5：原样传给 GPU suffix，由它续跑剩余 input_blocks
    suffix_calls.clear()
    cfg["zero_hybrid_stop_after"] = "input_blocks.5"
    hook3 = npr.make_npu_hook(parallel=True, log=logs.append)
    out3 = hook3({
        "conds": conds, "input": x, "sigma": sigma,
        "model": model, "model_options": {},
    })
    assert tuple(out3[0].shape) == (1, 4, 15, 21)
    assert fake_zero.calls[-1][-1] == "input_blocks.5"
    assert suffix_calls == [
        ((1, 4, 24, 16), 9, 15, 21, "input_blocks.5", True)]


def _attn_chunk_module(channels=128, depth_chunk=1, attn_chunk_tokens=0):
    import torch
    from npux.diffusion.zero_sdxl_unet import _ChunkSpec, _make_module

    g = torch.Generator().manual_seed(20261281)

    def rn(*shape, scale=0.08):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * scale

    inner = channels * 2
    pairs = []
    local = {}
    for j in range(depth_chunk):
        pre = f"blocks.{j}."
        for norm in ("norm1", "norm2", "norm3"):
            local[pre + norm + ".weight"] = 1.0 + rn(channels, scale=0.02)
            local[pre + norm + ".bias"] = rn(channels, scale=0.02)
        for attn in ("attn1", "attn2"):
            for qkv in ("to_q", "to_k", "to_v", "to_out.0"):
                local[pre + attn + "." + qkv + ".weight"] = rn(channels, channels)
                local[pre + attn + "." + qkv + ".bias"] = rn(channels)
        local[pre + "ff.net.0.proj.weight"] = rn(inner * 2, channels)
        local[pre + "ff.net.0.proj.bias"] = rn(inner * 2)
        local[pre + "ff.net.2.weight"] = rn(channels, inner)
        local[pre + "ff.net.2.bias"] = rn(channels)
    for name in local:
        pairs.append((name, name))
    spec = _ChunkSpec(
        name="attn_chunk_test", kind="layers", pairs=pairs,
        feeds=("x", "context"),
        meta={"channels": channels, "layer_start": 0,
              "depth_chunk": depth_chunk},
    )
    return _make_module(spec, local,
                        attn_chunk_tokens=attn_chunk_tokens).eval()


def test_z8_attention_query_chunk_matches_full_torch_and_zero_compile():
    import torch
    from npux.frontend.torch_export import TorchExportRunner

    g = torch.Generator().manual_seed(20261282)
    x = torch.randn(1, 10, 128, generator=g)      # N=10，chunk=4 -> 4+4+2
    ctx = torch.randn(1, 5, 128, generator=g)     # cross-attn M=5
    # 余数块 2 + 多块 + 小 N 走单块，三种情况都在同一模块内
    mod_full = _attn_chunk_module(attn_chunk_tokens=0)
    mod_chunk = _attn_chunk_module(attn_chunk_tokens=4)
    mod_big = _attn_chunk_module(attn_chunk_tokens=64)
    with torch.no_grad():
        ref = mod_full(x, ctx)
        got = mod_chunk(x, ctx)
        got_big = mod_big(x, ctx)
    assert tuple(got.shape) == (1, 10, 128)
    assert float((got - ref).abs().max()) < 1e-4
    assert float((got_big - ref).abs().max()) < 1e-4
    cos = float((got.reshape(-1) @ ref.reshape(-1)) /
                (got.reshape(-1).norm() * ref.reshape(-1).norm()))
    assert cos > 0.999999

    # 静态切片/拼接出的图可零编译执行（含自注意力 N=10、交叉注意力 N=10/M=5）
    runner = TorchExportRunner.from_module(
        mod_chunk, (x, ctx), zero_compile=True, strict=False)
    assert runner.degraded is False
    assert runner.compile_errors == {}
    with torch.no_grad():
        out = runner.run(x, ctx)
    assert tuple(out.shape) == (1, 10, 128)
    out_np = out.detach().numpy()
    ref_np = ref.detach().numpy()
    assert _cos_np(out_np, ref_np) > 0.9999
    summary = runner.summary()
    assert summary["zero_runtime"]["compile_calls"] == 0
    runner.close()


def test_z9_cross_attention_small_kv_not_query_chunked():
    """Z9-2：query/KV 都超过阈值才切块；短 context 交叉注意力保持整块。"""
    import torch
    from npux.frontend.torch_export import TorchExportRunner

    g = torch.Generator().manual_seed(20261293)
    x = torch.randn(1, 10, 128, generator=g)
    ctx = torch.randn(1, 5, 128, generator=g)
    mod_full = _attn_chunk_module(attn_chunk_tokens=0)
    mod_chunk5 = _attn_chunk_module(attn_chunk_tokens=5)
    with torch.no_grad():
        ref = mod_full(x, ctx)
        got = mod_chunk5(x, ctx)
    assert float((got - ref).abs().max()) < 1e-4

    runner = TorchExportRunner.from_module(
        mod_chunk5, (x, ctx), zero_compile=True, strict=False)
    assert runner.degraded is False
    # 自注意力 N=10>5 切为 2 块（2 个 Softmax）；交叉注意力 M=5<=5 不切（1 个 Softmax）
    n_softmax = sum(
        1 for seg in runner.plan.npu_segments if seg.graph is not None
        for op in seg.graph.ops if op.type == "Softmax")
    assert n_softmax == 3, n_softmax
    with torch.no_grad():
        out = runner.run(x, ctx)
    assert _cos_np(out.detach().numpy(), ref.detach().numpy()) > 0.9999
    assert runner.summary()["zero_runtime"]["compile_calls"] == 0
    runner.close()


def _cos_np(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def test_bf16_dynamic_range_fallback_keeps_f32_outside_f16_range():
    """BF16 动态范围兜底：超 FP16 上界或 <2^-24 的权重保留 f32（仍是 BF16 舍入值）。"""
    import torch

    class FakeF:
        def get_tensor(self, full):
            if full.endswith("big.weight"):
                return torch.tensor([[131072.0, -65536.0]], dtype=torch.float32)
            if full.endswith("tiny.weight"):
                return torch.tensor([[2.0 ** -30, 0.0]], dtype=torch.float32)
            return torch.tensor([[1.50390625, 2.0]], dtype=torch.float32)

    obj = ZeroSDXLUNet.__new__(ZeroSDXLUNet)
    obj.weight_mode = "bf16"
    obj._loras = None
    obj._bf16_f32_fallback = set()
    f = FakeF()
    normal = ZeroSDXLUNet._weight_f16(obj, "lin.weight", f)
    big = ZeroSDXLUNet._weight_f16(obj, "big.weight", f)
    tiny = ZeroSDXLUNet._weight_f16(obj, "tiny.weight", f)
    assert normal.dtype == np.float16
    assert obj._bf16_f32_fallback == {"big.weight", "tiny.weight"}
    # big: 131072 / -65536 在 BF16 精确且保留完整动态范围
    assert big.dtype == np.float32 and big.flags.writeable
    np.testing.assert_array_equal(
        big, torch.tensor([[131072.0, -65536.0]], dtype=torch.bfloat16).float().numpy())
    # tiny: 2^-30 在 BF16 精确，f16 会直接下溢成 0，f32 兜底保留
    assert tiny.dtype == np.float32
    assert float(tiny[0, 0]) == 2.0 ** -30 and float(tiny[0, 1]) == 0.0
    # 正常范围张量仍走 f16 存储
    assert normal.dtype == np.float16


def test_plugin_bake_lora_patches_merges_into_weights_without_backup(monkeypatch):
    """Z18：zero-only 加载阶段原地合并 LoRA patches，避免 ComfyUI 5GB CPU 备份。"""
    import types
    import torch

    npr = _load_plugin_runtime()
    model = {"w": torch.tensor([1.0, 2.0], dtype=torch.float32)}

    class FakePatcher:
        def __init__(self):
            self.model = model
            self.patches = {"w": [(0.5,)]}
            self.backup = {}
            self.load_device = "cpu"

        def patch_weight_to_device(self, k, device_to=None, return_weight=False):
            return model[k] * 2.0

    p = FakePatcher()
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    mp = types.ModuleType("comfy.model_patcher")
    mp.get_key_weight = lambda m, k: (m[k], None, None)
    utils = types.ModuleType("comfy.utils")

    def set_attr_param(m, k, v):
        m[k] = v

    utils.set_attr_param = set_attr_param
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_patcher", mp)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)

    logs = []
    n = npr._bake_lora_patches_into_model(p, logs.append)
    assert n == 1
    assert p.patches == {} and p.backup == {}
    assert torch.equal(model["w"], torch.tensor([2.0, 4.0]))
    assert any("已合并" in s for s in logs)


def test_plugin_native_clip_lazy_reload_rebuilds_on_next_encode(monkeypatch):
    """Z18：采样期释放原生 CLIP 后，下次文本编码按需重建 CLIP。"""
    import types

    npr = _load_plugin_runtime()
    clip = types.SimpleNamespace(
        _npux_ckpt_path="dummy.safetensors",
        cond_stage_model="old_cond",
        patcher="old_patcher",
        _npux_released=True,
        encode_from_tokens_scheduled=lambda tokens, *a, **k: ("sched", tokens),
        encode_from_tokens=lambda tokens, *a, **k: ("tok", tokens),
    )
    calls = []

    def load_clip(path, **kwargs):
        calls.append((path, kwargs))
        return (None, types.SimpleNamespace(cond_stage_model="new_cond", patcher="new_patcher"), None, None)

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    sd = types.ModuleType("comfy.sd")
    sd.load_checkpoint_guess_config = load_clip
    comfy.sd = sd
    fp = types.ModuleType("folder_paths")
    fp.get_folder_paths = lambda name: []
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.sd", sd)
    monkeypatch.setitem(sys.modules, "folder_paths", fp)

    logs = []
    npr._install_native_clip_lazy_reload(clip, logs.append)
    assert clip.encode_from_tokens_scheduled("x") == ("sched", "x")
    assert clip.cond_stage_model == "new_cond"
    assert clip.patcher == "new_patcher"
    assert clip._npux_released is False
    assert len(calls) == 1
    assert calls[0][0] == "dummy.safetensors"
    assert calls[0][1]["output_model"] is False
    assert calls[0][1]["output_vae"] is False
    assert calls[0][1]["output_clip"] is True
    # 已重建后不重复加载
    assert clip.encode_from_tokens_scheduled("y") == ("sched", "y")
    assert len(calls) == 1


def test_plugin_native_clip_lazy_reload_rebinds_shallow_clone(monkeypatch):
    """Z18 回归：enable_npu_clip 的浅拷贝必须把 lazy reload wrapper 重绑到 clone。

    ComfyUI 真实 CLIP 的 encode_from_tokens_scheduled 会调用 self.encode_from_tokens
    再走 self.load_model()；clone 把 load_model 覆盖成 noop 防止权重搬回 XPU。
    如果 wrapper 闭包仍绑定原 CLIP，clone 编码时会绕过 noop 把权重搬上 XPU，
    导致后续 NPU CLIP 导出 segs=[]。
    """
    import copy
    import types

    npr = _load_plugin_runtime()

    class DummyClip:
        def __init__(self):
            self._npux_ckpt_path = "dummy.safetensors"
            self.cond_stage_model = "old_cond"
            self.patcher = "old_patcher"
            self._npux_released = True
            self.load_model_calls = 0

        def load_model(self, tokens={}):
            self.load_model_calls += 1

        def encode_from_tokens(self, tokens, *a, **k):
            self.load_model(tokens)
            return ("tok", self.cond_stage_model, tokens)

        def encode_from_tokens_scheduled(self, tokens, *a, **k):
            return ("sched", self.encode_from_tokens(tokens, *a, **k))

    clip = DummyClip()
    calls = []

    def load_clip(path, **kwargs):
        calls.append((path, kwargs))
        return (None, types.SimpleNamespace(cond_stage_model="new_cond", patcher="new_patcher"), None, None)

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    sd = types.ModuleType("comfy.sd")
    sd.load_checkpoint_guess_config = load_clip
    comfy.sd = sd
    fp = types.ModuleType("folder_paths")
    fp.get_folder_paths = lambda name: []
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.sd", sd)
    monkeypatch.setitem(sys.modules, "folder_paths", fp)

    npr._install_native_clip_lazy_reload(clip, lambda m: None)
    clone = copy.copy(clip)
    clone.load_model = types.MethodType(lambda self, tokens={}: None, clone)
    clip._npux_lazy_rebind(clone)

    out = clone.encode_from_tokens_scheduled("x")
    assert out[0] == "sched"
    assert out[1][1] == "new_cond"
    assert clone.cond_stage_model == "new_cond"
    assert clone._npux_released is False
    assert clip.load_model_calls == 0
    assert len(calls) == 1
    # 共享 state：原 CLIP 看到已重载，不重复加载
    assert clip._npux_lazy_state["released"] is False
    assert clip.encode_from_tokens_scheduled("y")[1][1] == "new_cond"
    assert len(calls) == 1


def test_plugin_native_clip_lazy_reload_reattaches_npu_adapter(monkeypatch):
    """Z19：lazy reload 后按记录的设备模式重挂 NPU adapter；GPU only 不重挂。"""
    import types

    npr = _load_plugin_runtime()
    clip = types.SimpleNamespace(
        _npux_ckpt_path="dummy.safetensors",
        cond_stage_model=None,
        patcher=None,
        _npux_released=True,
        _npux_device_mode="NPU+GPU",
        encode_from_tokens_scheduled=lambda tokens, *a, **k: ("sched", tokens),
        encode_from_tokens=lambda tokens, *a, **k: ("tok", tokens),
    )
    loads = []

    def load_clip(path, **kwargs):
        loads.append((path, kwargs))
        return (None, types.SimpleNamespace(cond_stage_model="new_cond", patcher="new_patcher"), None, None)

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    sd = types.ModuleType("comfy.sd")
    sd.load_checkpoint_guess_config = load_clip
    comfy.sd = sd
    fp = types.ModuleType("folder_paths")
    fp.get_folder_paths = lambda name: []
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.sd", sd)
    monkeypatch.setitem(sys.modules, "folder_paths", fp)

    attach_calls = []
    npux_clip = types.ModuleType("npux_npu_clip")
    npux_clip.attach_npu_clip_adapters = (
        lambda target, mode: attach_calls.append((target, mode)) or 2
    )
    monkeypatch.setitem(sys.modules, "npux_npu_clip", npux_clip)

    logs = []
    npr._install_native_clip_lazy_reload(clip, logs.append)
    assert clip.encode_from_tokens_scheduled("x") == ("sched", "x")
    assert len(loads) == 1
    assert len(attach_calls) == 1
    assert attach_calls[0][0] is clip and attach_calls[0][1] == "NPU+GPU"
    assert any("重挂 NPU adapter 2 个" in s for s in logs)

    # 再次释放并切 GPU only：重载但绝不重挂 NPU adapter
    clip._npux_lazy_state["released"] = True
    clip._npux_device_mode = "GPU only"
    attach_calls.clear()
    assert clip.encode_from_tokens_scheduled("y") == ("sched", "y")
    assert len(loads) == 2
    assert attach_calls == []
    assert clip._npux_device_mode == "GPU only"
    assert clip._npux_lazy_state["device_mode"] == "GPU only"


def test_plugin_enable_npu_clip_reloads_before_attaching(monkeypatch):
    """Z19：NPUXDeviceSwitch 再次调用 enable_npu_clip 时先重载再挂 adapter。"""
    import copy
    import importlib.util
    import types

    pdir = os.path.join(ROOT, "comfy_plugin", "ComfyUI-NPUX")
    path = os.path.join(pdir, "npux_npu_clip.py")
    spec = importlib.util.spec_from_file_location("npux_npu_clip_z19test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    events = []

    class DummyClip:
        def __init__(self):
            self.cond_stage_model = None
            self._npux_lazy_state = {"released": True}
            self._npux_lazy_reload_installed = True
            self._npux_device_mode = "NPU+GPU"

        def _ensure(self, mode=None, attach=True):
            events.append(("ensure", mode, attach))
            self.cond_stage_model = "reloaded_cond"
            self._npux_lazy_state["released"] = False

    clip = DummyClip()
    clip._npux_lazy_ensure_loaded = clip._ensure
    monkeypatch.setattr(
        mod, "attach_npu_clip_adapters",
        lambda c, mode: events.append(("attach", mode, c.cond_stage_model)) or 2,
    )

    out = mod.enable_npu_clip(clip, ckpt_path="x.safetensors", mode="NPU only")
    assert events == [
        ("ensure", "NPU only", False),
        ("attach", "NPU only", "reloaded_cond"),
    ]
    assert out is not clip
    assert out._npux_device_mode == "NPU only"
    assert out._npux_ckpt_path == "x.safetensors"
    assert clip._npux_lazy_state["device_mode"] == "NPU only"
    assert copy.copy(out)._npux_device_mode == "NPU only"


def test_z30_gpu_suffix_from_zero_transposes_activation_and_crops(monkeypatch):
    """Z30：zero 内部转置激活交给标准 GPU UNet 前需转置回 (H,W)，输出裁回原 latent。"""
    import types
    import numpy as np
    import torch

    npr = _load_plugin_runtime()
    calls = []

    def fake_forward(ts, x, emb, ctx, opts, output_shape=None):
        calls.append((ts, tuple(x.shape), tuple(opts.get("original_shape", ()))))
        if ts == "middle":
            return x
        return x[:, :4]

    fake_mod = types.ModuleType("comfy.ldm.modules.diffusionmodules.openaimodel")
    fake_mod.forward_timestep_embed = fake_forward
    fake_mod.timestep_embedding = lambda t, dim, repeat_only=False: t.reshape(1, 1)
    for name in ("comfy", "comfy.ldm", "comfy.ldm.modules",
                 "comfy.ldm.modules.diffusionmodules"):
        m = types.ModuleType(name)
        m.__path__ = []
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.setitem(
        sys.modules, "comfy.ldm.modules.diffusionmodules.openaimodel", fake_mod)

    fake_unet = types.SimpleNamespace(
        model_channels=4,
        time_embed=lambda t: torch.zeros((1, 4), dtype=torch.float32),
        num_classes=None,
        middle_block="middle",
        output_blocks=["out0"],
        out=lambda h: h,
        dtype=torch.float32,
    )
    monkeypatch.setattr(npr, "_resolve_unet", lambda model_i: fake_unet)

    lat_h, lat_w = 3, 5  # 非方图：pad 后 NPU 转置空间 (rows=8, cols=4)，标准空间 (4, 8)
    h_np = np.arange(1, 1 + 4 * 8 * 4, dtype=np.float32).reshape(1, 4, 8, 4)
    hs_np = [np.full((1, 4, 8, 4), 1000.0, dtype=np.float32)]
    cond = [{"model_conds": {
        "c_crossattn": types.SimpleNamespace(cond=torch.zeros((1, 77, 2048))),
        "y": types.SimpleNamespace(cond=torch.zeros((1, 2816))),
    }}]
    model_i = types.SimpleNamespace(get_dtype_inference=lambda: torch.float32)
    x = torch.zeros((1, 4, lat_h, lat_w), dtype=torch.float32)

    out = npr._gpu_suffix_from_prefix(
        model_i, x, 999.0, cond, h_np, hs_np, lat_h, lat_w,
        stage="input", from_zero=True)
    expected = h_np.transpose(0, 1, 3, 2)[:, :, :lat_h, :lat_w]
    assert tuple(out.shape) == (1, 4, lat_h, lat_w)
    assert np.allclose(out.numpy(), expected)
    assert calls[0] == ("middle", (1, 4, 4, 8), (1, 4, 4, 8))
    assert calls[1] == ("out0", (1, 8, 4, 8), (1, 4, 4, 8))


def test_z31_gpu_suffix_from_input_blocks_k_runs_remaining_input_blocks(monkeypatch):
    """Z31：NPU 停在 input_blocks.k 后，GPU 续跑 k+1..末尾再 middle/output。"""
    import types
    import numpy as np
    import torch

    npr = _load_plugin_runtime()
    calls = []

    def fake_forward(ts, x, emb, ctx, opts, output_shape=None):
        calls.append(ts)
        if ts in ("in1", "in2", "middle"):
            return x + 1.0
        return x[:, :4]

    fake_mod = types.ModuleType("comfy.ldm.modules.diffusionmodules.openaimodel")
    fake_mod.forward_timestep_embed = fake_forward
    fake_mod.timestep_embedding = lambda t, dim, repeat_only=False: t.reshape(1, 1)
    for name in ("comfy", "comfy.ldm", "comfy.ldm.modules",
                 "comfy.ldm.modules.diffusionmodules"):
        m = types.ModuleType(name)
        m.__path__ = []
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.setitem(
        sys.modules, "comfy.ldm.modules.diffusionmodules.openaimodel", fake_mod)

    fake_unet = types.SimpleNamespace(
        model_channels=4,
        time_embed=lambda t: torch.zeros((1, 4), dtype=torch.float32),
        num_classes=None,
        input_blocks=["in0", "in1", "in2"],
        middle_block="middle",
        output_blocks=["out0", "out1", "out2"],
        out=lambda h: h,
        dtype=torch.float32,
    )
    monkeypatch.setattr(npr, "_resolve_unet", lambda model_i: fake_unet)

    lat_h, lat_w = 3, 5
    h_np = np.arange(1, 1 + 4 * 8 * 4, dtype=np.float32).reshape(1, 4, 8, 4)
    hs_np = [np.full((1, 4, 8, 4), 1000.0, dtype=np.float32)]  # 仅 input_blocks.0
    cond = [{"model_conds": {
        "c_crossattn": types.SimpleNamespace(cond=torch.zeros((1, 77, 2048))),
        "y": types.SimpleNamespace(cond=torch.zeros((1, 2816))),
    }}]
    model_i = types.SimpleNamespace(get_dtype_inference=lambda: torch.float32)
    x = torch.zeros((1, 4, lat_h, lat_w), dtype=torch.float32)

    out = npr._gpu_suffix_from_prefix(
        model_i, x, 999.0, cond, h_np, hs_np, lat_h, lat_w,
        stage="input_blocks.0", from_zero=True)
    expected = h_np.transpose(0, 1, 3, 2)[:, :, :lat_h, :lat_w] + 3.0
    assert tuple(out.shape) == (1, 4, lat_h, lat_w)
    assert np.allclose(out.numpy(), expected)
    assert calls == ["in1", "in2", "middle", "out0", "out1", "out2"]


def test_z36_device_switch_hybrid_vae_backend_config(monkeypatch):
    """Z39：NPU+GPU 默认 VAE 走 GPU；显式 npu 可切回 NPU；NPU only 永远 NPU。"""
    import types

    pdir = os.path.join(ROOT, "comfy_plugin", "ComfyUI-NPUX")
    if pdir not in sys.path:
        sys.path.insert(0, pdir)

    logs = []
    state = {"config": {}}
    fake_npr = types.ModuleType("npux_plugin_runtime")
    fake_npr.get_state = lambda: state
    fake_npr.plugin_log = lambda msg, config=None: logs.append(str(msg))
    fake_npr.patch_model_with_mode = lambda m, en, par: ("patched", en, par)

    calls = []
    fake_clip = types.ModuleType("npux_npu_clip")
    fake_clip.enable_npu_clip = lambda c, ckpt, mode="NPU+GPU": calls.append(("clip", mode)) or ("clip_npu", c)
    fake_vae = types.ModuleType("npux_npu_vae")
    fake_vae.enable_npu_vae = lambda v, ckpt, mode="NPU+GPU": calls.append(("vae", mode)) or ("vae_npu", v)

    monkeypatch.setitem(sys.modules, "npux_plugin_runtime", fake_npr)
    monkeypatch.setitem(sys.modules, "npux_npu_clip", fake_clip)
    monkeypatch.setitem(sys.modules, "npux_npu_vae", fake_vae)
    monkeypatch.setitem(sys.modules, "npux_generic_torch", types.ModuleType("npux_generic_torch"))

    path = os.path.join(pdir, "npux_plugin_nodes.py")
    spec = importlib.util.spec_from_file_location("npux_plugin_nodes_z36test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sw = mod.NPUXDeviceSwitch()

    # 默认（未配置）：NPU+GPU 下 CLIP/VAE 都保持原生 GPU
    out = sw.apply("m", device="NPU+GPU", clip="c", vae="v")
    assert out[0] == ("patched", True, True)
    assert out[1] == "c" and out[2] == "v"
    assert calls == []
    assert any("clip=GPU-only (NPU idle), vae=GPU-only (NPU idle)" in msg for msg in logs)

    # 显式 VAE 走 NPU（CLIP 仍默认 GPU）
    calls.clear(); logs.clear()
    state["config"] = {"hybrid_vae_backend": "npu"}
    out2 = sw.apply("m", device="NPU+GPU", clip="c", vae="v")
    assert out2[1] == "c"
    assert out2[2] == ("vae_npu", "v")
    assert calls == [("vae", "NPU+GPU")]
    assert any("clip=GPU-only (NPU idle), vae=NPU" in msg for msg in logs)

    # NPU only 永远 NPU（即使配置 gpu）
    calls.clear(); logs.clear()
    state["config"] = {"hybrid_vae_backend": "gpu"}
    out3 = sw.apply("m", device="NPU only", clip="c", vae="v")
    assert out3[1] == ("clip_npu", "c") and out3[2] == ("vae_npu", "v")
    assert calls == [("clip", "NPU only"), ("vae", "NPU only")]


def test_z37_device_switch_hybrid_clip_backend_config(monkeypatch):
    """Z39：NPU+GPU 默认 CLIP/VAE 走 GPU；显式 npu 可切回；NPU only/GPU only 语义不变。"""
    import types

    pdir = os.path.join(ROOT, "comfy_plugin", "ComfyUI-NPUX")
    if pdir not in sys.path:
        sys.path.insert(0, pdir)

    class Obj:
        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return f"Obj({self.name})"

    logs = []
    state = {"config": {}}
    fake_npr = types.ModuleType("npux_plugin_runtime")
    fake_npr.get_state = lambda: state
    fake_npr.plugin_log = lambda msg, config=None: logs.append(str(msg))
    fake_npr.patch_model_with_mode = lambda m, en, par: ("patched", en, par)

    calls = []
    fake_clip = types.ModuleType("npux_npu_clip")
    fake_clip.enable_npu_clip = lambda c, ckpt, mode="NPU+GPU": calls.append(("clip", mode)) or Obj("clip_npu")
    fake_vae = types.ModuleType("npux_npu_vae")
    fake_vae.enable_npu_vae = lambda v, ckpt, mode="NPU+GPU": calls.append(("vae", mode)) or Obj("vae_npu")

    monkeypatch.setitem(sys.modules, "npux_plugin_runtime", fake_npr)
    monkeypatch.setitem(sys.modules, "npux_npu_clip", fake_clip)
    monkeypatch.setitem(sys.modules, "npux_npu_vae", fake_vae)
    monkeypatch.setitem(sys.modules, "npux_generic_torch", types.ModuleType("npux_generic_torch"))

    path = os.path.join(pdir, "npux_plugin_nodes.py")
    spec = importlib.util.spec_from_file_location("npux_plugin_nodes_z37test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sw = mod.NPUXDeviceSwitch()

    # 默认（未配置）：CLIP/VAE 都走原生 GPU
    c0, v0 = Obj("clip"), Obj("vae")
    o0 = sw.apply("m", device="NPU+GPU", clip=c0, vae=v0)
    assert o0[1] is c0 and o0[2] is v0
    assert calls == []
    assert getattr(c0, "_npux_device_mode") == "GPU only"
    assert getattr(v0, "_npux_device_mode") == "GPU only"
    assert any("clip=GPU-only (NPU idle), vae=GPU-only (NPU idle)" in msg for msg in logs)

    # 显式两者都 NPU
    calls.clear(); logs.clear()
    state["config"] = {"hybrid_clip_backend": "npu", "hybrid_vae_backend": "npu"}
    c1, v1 = Obj("clip"), Obj("vae")
    o1 = sw.apply("m", device="NPU+GPU", clip=c1, vae=v1)
    assert o1[1].name == "clip_npu" and o1[2].name == "vae_npu"
    assert calls == [("clip", "NPU+GPU"), ("vae", "NPU+GPU")]
    assert any("clip=NPU, vae=NPU" in msg for msg in logs)

    # 仅 CLIP NPU，VAE 保持默认 GPU
    calls.clear(); logs.clear()
    state["config"] = {"hybrid_clip_backend": "npu", "hybrid_vae_backend": "gpu"}
    c2, v2 = Obj("clip"), Obj("vae")
    o2 = sw.apply("m", device="NPU+GPU", clip=c2, vae=v2)
    assert o2[1].name == "clip_npu" and o2[2] is v2
    assert calls == [("clip", "NPU+GPU")]
    assert getattr(v2, "_npux_device_mode") == "GPU only"
    assert any("clip=NPU, vae=GPU-only (NPU idle)" in msg for msg in logs)

    # 仅 VAE NPU，CLIP 保持默认 GPU
    calls.clear(); logs.clear()
    state["config"] = {"hybrid_clip_backend": "xpu", "hybrid_vae_backend": "npu"}
    c3, v3 = Obj("clip"), Obj("vae")
    o3 = sw.apply("m", device="NPU+GPU", clip=c3, vae=v3)
    assert o3[1] is c3 and o3[2].name == "vae_npu"
    assert calls == [("vae", "NPU+GPU")]
    assert getattr(c3, "_npux_device_mode") == "GPU only"
    assert any("clip=GPU-only (NPU idle), vae=NPU" in msg for msg in logs)

    # NPU only 永远 NPU（即使配置 gpu）
    calls.clear(); logs.clear()
    state["config"] = {"hybrid_clip_backend": "gpu", "hybrid_vae_backend": "gpu"}
    c4, v4 = Obj("clip"), Obj("vae")
    o4 = sw.apply("m", device="NPU only", clip=c4, vae=v4)
    assert o4[1].name == "clip_npu" and o4[2].name == "vae_npu"
    assert calls == [("clip", "NPU only"), ("vae", "NPU only")]
    assert any("clip=NPU, vae=NPU" in msg for msg in logs)

    # GPU only 原样透传
    calls.clear(); logs.clear()
    c5, v5 = Obj("clip"), Obj("vae")
    o5 = sw.apply("m", device="GPU only", clip=c5, vae=v5)
    assert o5[1] is c5 and o5[2] is v5
    assert calls == []
    assert getattr(c5, "_npux_device_mode") == "GPU only"
    assert any("clip=GPU, vae=GPU" in msg for msg in logs)


def test_z37_offload_native_clip_policy():
    """Z37：hybrid_clip_backend=gpu 默认不释放原生 CLIP（避免换提示词重载）。"""
    pdir = os.path.join(ROOT, "comfy_plugin", "ComfyUI-NPUX")
    if pdir not in sys.path:
        sys.path.insert(0, pdir)
    import npux_plugin_runtime as npr

    f = npr._should_offload_native_clip_for_sampling
    assert f({}, 0) is False
    assert f({"hybrid_clip_backend": "npu"}, 0) is True
    assert f({"hybrid_clip_backend": "gpu"}, 0) is False
    assert f({"hybrid_clip_backend": "gpu", "offload_native_clip_for_sampling": True}, 0) is True
    assert f({"hybrid_clip_backend": "npu", "offload_native_clip_for_sampling": False}, 0) is False
    assert f({}, 1) is False
    assert f({"hybrid_clip_backend": "npu"}, 1) is False
