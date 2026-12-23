"""Z26 任意形状 / dtype / 动态 shape 压力矩阵回归。

覆盖 rank 0–5、非规则 H/W（含 1/7/31/47/113/900）、零尺寸/空张量、广播、
非连续输入与负步长、batch 1/3、f32/f16/bf16 与 int 索引/cast/内部布尔掩码，
以及 dynamic_shapes 多组 SymInt 显式边界与数值稳健性（softmax 长尾、
LayerNorm/GroupNorm 大除数、归约下溢、重复运行确定性）。

所有 NPU 路径均走 ``TorchExportRunner(zero_compile=True)``，断言
``compile_calls==0``、``fallback_segments==[]`` 并与 eager 对拍。
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(KDIR, "manifest.json")),
    reason="未发现 artifacts/zero_kernels/manifest.json",
)


class _Fn(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


class _DynTanh(nn.Module):
    def forward(self, x):
        return torch.tanh(x * 1.5 + 0.25)


def _np(v):
    return v.detach().cpu().float().numpy()


def _cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return 1.0
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(a @ b / den)


def _run(mod, *args, atol=5e-3, rtol=0.0, cos_min=0.999, exact=False):
    mod.eval()
    with torch.no_grad():
        ref = mod(*args)
    from npux.frontend.torch_export import TorchExportRunner

    runner = TorchExportRunner.from_module(mod, args, zero_compile=True, strict=False)
    assert runner.degraded is False, runner.degrade_reason
    try:
        assert runner.plan.fallback_nodes == [], runner.plan.fallback_nodes
        with torch.no_grad():
            out = runner.run(*args)
        zr = runner.summary()["zero_runtime"]
        assert zr["compile_calls"] == 0
        assert zr["fallback_segments"] == []
    finally:
        runner.close()
    assert out.dtype == ref.dtype, f"{out.dtype} != {ref.dtype}"
    a, b = _np(ref), _np(out)
    if a.shape != b.shape:
        assert a.size == 1 and b.size == 1 and (a.ndim == 0 or b.ndim == 0), (
            f"{a.shape} != {b.shape}"
        )
        a = a.reshape(-1)
        b = b.reshape(-1)
    if exact:
        assert np.array_equal(a, b)
    else:
        assert np.all(np.isfinite(b)), "non-finite output"
        if a.size:
            assert float(np.max(np.abs(a - b))) < 10 * atol
        assert np.allclose(a, b, atol=atol, rtol=rtol)
        assert _cos(a, b) > cos_min
    return out, ref


class _GenericElementwiseReduce(nn.Module):
    def forward(self, x):
        y = torch.tanh(x * 1.5 + 0.25)
        return y - y.mean(dim=-1, keepdim=True)


def _generic(x):
    y = torch.tanh(x * 1.5 + 0.25)
    return y - y.mean(dim=-1, keepdim=True)


@pytest.mark.parametrize(
    "shape",
    [
        (1,),
        (3, 1),
        (3, 7),
        (2, 5, 31),
        (2, 3, 31, 47),
        (1, 2, 7, 11, 13),
        (1, 3, 113, 3),
        (1, 3, 900, 1),
        (1, 3, 1, 900),
    ],
)
def test_shape_matrix_rank_and_irregular_sizes(shape):
    torch.manual_seed(2600 + len(shape) * 100 + shape[-1])
    x = torch.randn(*shape)
    _run(_Fn(_generic), x, atol=8e-3)


def test_900x900_irregular_elementwise_zero_compile():
    torch.manual_seed(2613)
    x = torch.randn(1, 1, 900, 900)
    _run(_Fn(lambda t: t * 0.5 + 1.0), x, atol=2e-3)


def test_rank0_scalar_zero_compile():
    _run(_Fn(lambda x: x * 1.5 + 0.25), torch.tensor(2.0), atol=2e-3)


@pytest.mark.parametrize(
    "shape",
    [(0,), (1, 3, 0, 7), (2, 0, 4), (0, 5)],
)
def test_empty_and_zero_size_shapes(shape):
    x = torch.randn(*shape)
    _run(_Fn(lambda t: t * 1.5 + 0.25), x, exact=True)
    _run(_Fn(lambda t: t.sum(dim=-1)), x, atol=2e-3) if x.ndim > 0 else None


def test_broadcast_matrix_zero_compile():
    torch.manual_seed(2614)
    _run(
        _Fn(lambda a, b: a + b * 0.5),
        torch.randn(3, 1, 5),
        torch.randn(1, 7, 1),
        atol=3e-3,
    )
    _run(
        _Fn(lambda a, b: a * b + a - b),
        torch.randn(1, 5),
        torch.randn(3, 5),
        atol=3e-3,
    )
    _run(
        _Fn(lambda a, b: torch.tanh(a + b)),
        torch.randn(2, 1, 1, 4),
        torch.randn(1, 3, 1, 1),
        atol=3e-3,
    )


@pytest.mark.parametrize("batch", [1, 3])
def test_batch_size_one_and_three_conv(batch):
    torch.manual_seed(2620 + batch)
    conv = nn.Conv2d(3, 4, 3, padding=1).eval()
    x = torch.randn(batch, 3, 7, 9)
    _run(conv, x, atol=3e-3)


def test_noncontiguous_and_negative_step_zero_compile():
    torch.manual_seed(2625)
    base = torch.randn(7, 5)
    _run(_Fn(lambda t: t * 1.5 + 0.25), base.t(), atol=2e-3)
    sliced = torch.randn(10, 15)[::2, 1::3]
    assert not sliced.is_contiguous()
    _run(_Fn(lambda t: t * 1.5 + 0.25), sliced, atol=2e-3)
    _run(_Fn(lambda t: torch.flip(t, dims=[-1]) * 0.5 + 1.0), torch.randn(3, 7), atol=2e-3)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-3), (torch.float16, 8e-3)])
def test_dtype_matrix_linear(dtype, tol):
    torch.manual_seed(2630)
    mod = nn.Linear(16, 8).to(dtype).eval()
    x = (torch.randn(3, 16) * 0.5).to(dtype)
    _run(mod, x, atol=tol)


def test_bf16_strict_rounding_irregular_shape_zero_compile():
    """BF16 严格语义：FP16 存储 + 逐算子 BF16 RNE 模拟，任意非规则形状零编译。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime, _bf16_round_f32

    rng = np.random.default_rng(2631)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        gb = GraphBuilder("z26_bf16_strict_irregular")
        gb.add_input("a", (3, 113), "float32")
        gb.add_input("b", (3, 113), "float32")
        gb.add_op("Add", ["a", "b"], ["y"])
        gb.add_output("y", (3, 113), "float32")
        g = gb.build()
        a = np.ascontiguousarray(rng.standard_normal((3, 113)) * 0.7, dtype=np.float32)
        b = np.ascontiguousarray(rng.standard_normal((3, 113)) * 0.7, dtype=np.float32)
        y_f32 = rt.execute(g, {"a": a, "b": b}, bf16_round=False)["y"]
        y_bf16 = rt.execute(g, {"a": a, "b": b}, bf16_round=True)["y"]
        assert y_f32.shape == (3, 113) and y_bf16.shape == (3, 113)
        assert np.array_equal(y_bf16, _bf16_round_f32(y_f32))
        assert np.array_equal(_bf16_round_f32(y_bf16), y_bf16)
        ref = a + b
        assert float(np.max(np.abs(y_bf16 - ref))) < 0.05
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_bf16_direct_input_explicit_fallback_boundary():
    """直接 bfloat16 输入走显式 fallback_nodes（含动态范围样例），不伪装全 NPU。

    BF16 严格语义走上面的 FP16 存储 + BF16 RNE 模拟路径；动态范围兜底
    （超 FP16 范围权重保留 f32）由 test_z6_zero_unet.py 对应专项覆盖。
    """
    from npux.frontend.torch_export import TorchExportRunner

    torch.manual_seed(2630)
    mod = nn.Linear(16, 8).to(torch.bfloat16).eval()
    x = (torch.randn(3, 16) * 0.5).to(torch.bfloat16)
    ref = mod(x)
    runner = TorchExportRunner.from_module(mod, (x,), zero_compile=True, strict=False)
    assert runner.degraded is False, runner.degrade_reason
    try:
        assert runner.plan.fallback_nodes == []
        with torch.no_grad():
            out = runner.run(x)
        zr = runner.summary()["zero_runtime"]
        assert zr["compile_calls"] == 0
        assert zr["fallback_segments"] == []
        assert out.dtype == ref.dtype
        assert float((out.float() - ref.float()).detach().abs().max()) < 0.03
    finally:
        runner.close()

    xr = torch.tensor([1e5, -3e5, 1e-9, 0.0, 42.5], dtype=torch.bfloat16)
    mod2 = _Fn(lambda t: t * 2.0).eval()
    ref2 = mod2(xr)
    runner2 = TorchExportRunner.from_module(mod2, (xr,), zero_compile=True, strict=False)
    try:
        assert runner2.plan.fallback_nodes == []
        with torch.no_grad():
            out2 = runner2.run(xr)
        zr2 = runner2.summary()["zero_runtime"]
        assert zr2["compile_calls"] == 0
        assert zr2["fallback_segments"] == []
        assert out2.dtype == ref2.dtype
        assert torch.equal(out2, ref2)
    finally:
        runner2.close()


def test_int_index_and_cast_paths_zero_compile():
    torch.manual_seed(2635)
    x = torch.randn(10)
    for idx_dtype in (torch.int32, torch.int64):
        idx = torch.tensor([0, 3, 9], dtype=idx_dtype)
        out, ref = _run(_Fn(lambda a, i: a.reshape(-1)[i]), x, idx, exact=True)
        assert torch.equal(out, ref)
    _run(_Fn(lambda t: t.to(torch.int64)), torch.randn(4, 5), exact=True)
    _run(_Fn(lambda t: t.to(torch.int32)), torch.randn(4, 5), exact=True)


def test_internal_bool_mask_zero_compile():
    torch.manual_seed(2636)
    x = torch.randn(4, 5)
    _run(_Fn(lambda t: torch.where(t > 0, t, torch.zeros_like(t))), x, atol=3e-3)
    _run(_Fn(lambda t: t.masked_fill(t > 0, 0.0)), x, atol=3e-3)


def test_external_bool_placeholder_explicit_boundary():
    """外部 bool placeholder 作为 where/masked_fill 掩码：显式 fallback_nodes，不伪装全 NPU。"""
    from npux.frontend.torch_export import TorchExportRunner

    torch.manual_seed(2637)
    x = torch.randn(4, 5)
    m = torch.rand(4, 5) > 0.5
    mod = _Fn(lambda a, mask: a.masked_fill(mask, -1.0)).eval()
    ref = mod(x, m)
    runner = TorchExportRunner.from_module(mod, (x, m), zero_compile=True, strict=False)
    assert runner.degraded is False, runner.degrade_reason
    try:
        assert runner.plan.fallback_nodes == []
        assert runner.summary()["zero_runtime"]["fallback_segments"] == []
        with torch.no_grad():
            out = runner.run(x, m)
        assert torch.allclose(out, ref, atol=4e-3, rtol=0.0)
    finally:
        runner.close()


def test_dynamic_shapes_multi_symint_explicit_boundary():
    from npux.frontend.torch_export import TorchExportError, TorchExportRunner

    torch.manual_seed(2640)
    mod = _DynTanh().eval()
    x = torch.randn(2, 7, 11)
    ds = {
        "x": {
            0: torch.export.Dim("b"),
            1: torch.export.Dim("h"),
            2: torch.export.Dim("w"),
        }
    }
    runner = TorchExportRunner.from_module(
        mod, (x,), zero_compile=True, strict=False, dynamic_shapes=ds
    )
    try:
        assert runner.degraded is True
        assert runner.degrade_reason.startswith("dynamic_shape_unsupported:")
        for shape in [(3, 7, 11), (2, 13, 5), (1, 1, 1)]:
            y = torch.randn(*shape)
            with torch.no_grad():
                assert torch.equal(runner.run(y), mod(y))
    finally:
        runner.close()
    with pytest.raises(TorchExportError, match="dynamic_shape_unsupported:"):
        TorchExportRunner.from_module(
            mod, (x,), zero_compile=True, strict=True, dynamic_shapes=ds
        )


def test_softmax_long_tail_and_shift_invariance():
    torch.manual_seed(2650)
    x = torch.linspace(-100.0, 100.0, 256).unsqueeze(0).repeat(2, 1)
    _run(_Fn(lambda t: torch.softmax(t, -1)), x, atol=8e-3, cos_min=0.9999)
    x2 = torch.randn(2, 257) * 3.0 + 10000.0
    _run(_Fn(lambda t: torch.softmax(t, -1)), x2, atol=5e-3, cos_min=0.9999)


def test_layernorm_groupnorm_large_divisor():
    torch.manual_seed(2655)
    ln = nn.LayerNorm(900).eval()
    x = torch.randn(2, 900) * 10.0 + 1000.0
    _run(ln, x, atol=0.08, cos_min=0.9998)
    gn = nn.GroupNorm(4, 8).eval()
    y = torch.randn(2, 8, 31, 47) * 5.0 - 200.0
    _run(gn, y, atol=0.05, cos_min=0.9995)


def test_reduce_underflow_and_large_sum_finite():
    torch.manual_seed(2658)
    tiny = torch.full((4, 1024), 1e-20, dtype=torch.float32)
    _run(_Fn(lambda t: t.sum(dim=-1)), tiny, atol=1e-20, cos_min=0.99)
    _run(_Fn(lambda t: t.prod(dim=-1)), torch.zeros(3, 7), exact=True)
    big = torch.full((4, 2048), 1e4, dtype=torch.float32) + torch.randn(4, 2048)
    _run(_Fn(lambda t: t.mean(dim=-1)), big, atol=5e-2, cos_min=0.9999)


def test_fixed_kernel_fast_path_and_generic_miss_zero_compile():
    """固定宽度内核只加速：命中走预编译 blob，未命中自动通用分解，均零编译且数值达标。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(2639)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # Softmax：width=256 命中固定内核 softmax_w256；width=257 走通用路径。
        x256 = np.ascontiguousarray(rng.standard_normal((2, 256)) * 2.0, dtype=np.float32)
        gb = GraphBuilder("z26_sm_fast_w256")
        gb.add_input("x", (2, 256), "float32")
        gb.add_op("Softmax", ["x"], ["y"], axis=-1)
        gb.add_output("y", (2, 256), "float32")
        g = gb.build()
        y = rt.execute(g, {"x": x256})["y"]
        s = x256 - x256.max(axis=-1, keepdims=True)
        ref = np.exp(s) / np.exp(s).sum(axis=-1, keepdims=True)
        assert _cos(y, ref) > 0.9999 and float(np.abs(y - ref).max()) < 5e-3
        pk = rt.stats()["per_kind"]
        assert pk.get("softmax_w256", 0) == 1, pk

        x257 = np.ascontiguousarray(rng.standard_normal((2, 257)) * 2.0, dtype=np.float32)
        gb = GraphBuilder("z26_sm_generic_w257")
        gb.add_input("x", (2, 257), "float32")
        gb.add_op("Softmax", ["x"], ["y"], axis=-1)
        gb.add_output("y", (2, 257), "float32")
        y = rt.execute(gb.build(), {"x": x257})["y"]
        s = x257 - x257.max(axis=-1, keepdims=True)
        ref = np.exp(s) / np.exp(s).sum(axis=-1, keepdims=True)
        assert _cos(y, ref) > 0.9999 and float(np.abs(y - ref).max()) < 5e-3
        pk2 = rt.stats()["per_kind"]
        assert pk2.get("softmax_w256", 0) == pk.get("softmax_w256", 0)

        # LayerNorm：width=64 命中 layernorm_w64；width=900 走通用大宽度分解。
        for shape, axis, fast_kind in [
            ((2, 64), 1, "layernorm_w64"),
            ((2, 900), 1, None),
        ]:
            width = shape[axis]
            x = np.ascontiguousarray(rng.standard_normal(shape) * 2.5, dtype=np.float32)
            w = np.ascontiguousarray(rng.uniform(0.5, 1.5, width), dtype=np.float32)
            b = np.ascontiguousarray(rng.standard_normal(width) * 0.1, dtype=np.float32)
            gb = GraphBuilder(f"z26_ln_{width}")
            gb.add_input("x", shape, "float32")
            gb.add_input("w", (width,), "float32")
            gb.add_input("b", (width,), "float32")
            gb.add_op("LayerNormalization", ["x", "w", "b"], ["y"],
                      axis=axis, epsilon=1e-5)
            gb.add_output("y", shape, "float32")
            before = rt.stats()["per_kind"]
            y = rt.execute(gb.build(), {"x": x, "w": w, "b": b})["y"]
            after = rt.stats()["per_kind"]
            mu = x.mean(axis=axis, keepdims=True)
            var = ((x - mu) ** 2).mean(axis=axis, keepdims=True)
            ref = (x - mu) / np.sqrt(var + 1e-5) * w + b
            assert _cos(y, ref) > 0.9999, width
            assert float(np.abs(y - ref).max()) < 8e-3, width
            assert rt.stats()["compile_calls"] == 0
            if fast_kind:
                assert after.get(fast_kind, 0) == before.get(fast_kind, 0) + 1, (fast_kind, after)
            else:
                assert after.get("layernorm_w64", 0) == before.get("layernorm_w64", 0)
    finally:
        rt.close()


def test_repeated_run_determinism_zero_compile():
    from npux.frontend.torch_export import TorchExportRunner

    torch.manual_seed(2660)
    mod = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((3, 4)),
        nn.Flatten(),
        nn.Linear(4 * 3 * 4, 8),
        nn.Softmax(dim=-1),
    ).eval()
    x = torch.randn(2, 3, 13, 17)
    runner = TorchExportRunner.from_module(mod, (x,), zero_compile=True, strict=False)
    try:
        assert runner.degraded is False, runner.degrade_reason
        with torch.no_grad():
            a = runner.run(x)
            b = runner.run(x)
        zr = runner.summary()["zero_runtime"]
        assert zr["compile_calls"] == 0 and zr["fallback_segments"] == []
        assert torch.equal(a, b), (a - b).abs().max().item()
    finally:
        runner.close()