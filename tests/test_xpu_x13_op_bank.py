"""X13：第二梯队算子的数值对拍（真实 NPU 跑，不只看切分）。

覆盖 batch A（统计/取整/余数/argmax/topk/triu）与 batch B（flip/roll/repeat/
repeat_interleave/unbind/pixel_shuffle/unfold/conv1d/上采样变体/非零 pad 模式/
ceil_mode 池化/cumsum/sign）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.torch_export import TorchExportRunner, partition_exported  # noqa: E402

torch.set_num_threads(1)


def _require_npu():
    from npux.backends.npu import NpuBackend

    backend = NpuBackend()
    if not backend.available():
        pytest.skip("NPU 不可用")
    return backend


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    denom = a.norm() * b.norm()
    if float(denom) == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a @ b) / (denom + 1e-12))


def _run(module, args, *, cos_min=0.9999, maxabs_max=5e-3, check_all_npu=True):
    backend = _require_npu()
    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(module, args, backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(*args)
        if check_all_npu:
            assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert out.shape == ref.shape, (out.shape, ref.shape)
        c = _cos(out, ref)
        assert c >= cos_min, f"cos={c:.7f}"
        if maxabs_max is not None:
            m = float((out.float() - ref.float()).abs().max())
            assert m <= maxabs_max, f"maxabs={m:.3e}"
        return out, ref
    finally:
        runner.close()


def _m(fn):
    class _M(nn.Module):
        def forward(self, x):
            return fn(x)

    return _M()


def _x2():
    return torch.randn(2, 8)


def _x4():
    return torch.randn(2, 3, 8, 8)


def _x4g():
    return torch.randn(2, 4, 8, 8)


# ---------------------------------------------------------------- batch A


def test_round_numeric():
    x = torch.randn(2, 8) * 3
    _run(_m(torch.round).eval(), (x,))


def test_triu_tril_numeric():
    x = torch.randn(4, 4)
    _run(_m(lambda t: torch.triu(t.unsqueeze(0))).eval(), (x,), maxabs_max=1e-3)
    _run(_m(lambda t: torch.tril(t.unsqueeze(0))).eval(), (x,), maxabs_max=1e-3)


def test_threshold_numeric():
    x = _x2()
    _run(_m(lambda t: F.threshold(t, 0.0, 0.0)).eval(), (x,), maxabs_max=2e-3)


def test_fmod_remainder_div_floor_numeric():
    x = _x2() * 3
    # 余数在「x 接近除数的整数倍」处会被 f16 量化放大到 ~3e-3，属精度地板。
    _run(_m(lambda t: torch.fmod(t, 2.0)).eval(), (x,), maxabs_max=3e-3)
    _run(_m(lambda t: torch.remainder(t, 2.0)).eval(), (x,), maxabs_max=3e-3)
    _run(_m(lambda t: torch.div(t, 2.0, rounding_mode="floor")).eval(), (x,))


def test_clamp_tensor_bounds_numeric():
    x = _x2()
    lo = torch.full((1,), -0.5)
    hi = torch.full((1,), 0.5)
    _run(_m(lambda t: torch.clamp(t, min=lo, max=hi)).eval(), (x,), maxabs_max=2e-3)


def test_sign_numeric():
    x = torch.randn(2, 8) + 0.3  # 避开 0 附近的分辨极限
    _run(_m(torch.sign).eval(), (x,), maxabs_max=0.0)


def test_logsumexp_numeric():
    x = _x2()
    _run(_m(lambda t: torch.logsumexp(t, dim=-1, keepdim=True)).eval(), (x,),
         maxabs_max=2e-3)
    _run(_m(lambda t: torch.logsumexp(t, dim=-1)).eval(), (x,), maxabs_max=2e-3)


def test_var_std_numeric():
    # E[x²]−E[x]² 在均值附近有相消放大，f16 下 ~2.5e-3 属精度地板，阈值给 3e-3。
    x = _x2()
    _run(_m(lambda t: torch.var(t, dim=-1, keepdim=True, unbiased=False)).eval(), (x,),
         maxabs_max=3e-3)
    _run(_m(lambda t: torch.var(t, dim=-1, keepdim=True, unbiased=True)).eval(), (x,),
         maxabs_max=3e-3)
    _run(_m(lambda t: torch.std(t, dim=-1, unbiased=True)).eval(), (x,), maxabs_max=3e-3)


def test_prod_and_norm_p1_numeric():
    x = torch.rand(2, 8) + 0.5
    _run(_m(lambda t: torch.prod(t, dim=-1)).eval(), (x,), maxabs_max=5e-3)
    _run(_m(lambda t: torch.norm(t, p=1, dim=-1)).eval(), (x,), maxabs_max=5e-3)


def test_argmax_and_topk_numeric():
    x = _x2()
    out, _ = _run(_m(lambda t: torch.argmax(t, dim=-1)).eval(), (x,), maxabs_max=0.0)
    assert out.dtype == torch.int64
    vals, _ = _run(_m(lambda t: torch.topk(t, 2, dim=-1).values).eval(), (x,),
                   maxabs_max=2e-3)
    assert vals.shape == (2, 2)


def test_cumsum_numeric():
    x = _x2()
    _run(_m(lambda t: torch.cumsum(t, dim=-1)).eval(), (x,), maxabs_max=1e-2)


# ---------------------------------------------------------------- batch B


def test_flip_roll_numeric():
    x = _x4()
    _run(_m(lambda t: torch.flip(t, dims=[2])).eval(), (x,), maxabs_max=2e-3)
    _run(_m(lambda t: torch.flip(t, dims=[1, 3])).eval(), (x,), maxabs_max=2e-3)
    _run(_m(lambda t: torch.roll(t, 2, dims=2)).eval(), (x,), maxabs_max=2e-3)


def test_repeat_repeat_interleave_numeric():
    x = _x2()
    _run(_m(lambda t: t.repeat(1, 3)).eval(), (x,), maxabs_max=2e-3)
    _run(_m(lambda t: torch.repeat_interleave(t, 2, dim=1)).eval(), (x,), maxabs_max=2e-3)


def test_unbind_numeric():
    x = torch.randn(2, 8, 16)
    _run(_m(lambda t: t.unbind(dim=1)[2]).eval(), (x,), maxabs_max=2e-3)


def test_pixel_shuffle_numeric():
    x = torch.randn(1, 4, 8, 8)
    _run(_m(lambda t: F.pixel_shuffle(t, 2)).eval(), (x,), maxabs_max=0.0)


def test_unfold_numeric():
    x = _x2()
    # 纯切片/拼接图，理论上无算术误差；但 VCL 用 f16 执行，端口来回转换会带
    # ~5e-4 的量化噪声，所以口径放到 1e-3（cos 仍要 0.9999 以上）。
    _run(_m(lambda t: t.unfold(1, 4, 4)).eval(), (x,), maxabs_max=1e-3)


def test_conv1d_numeric():
    torch.manual_seed(0)
    conv = nn.Conv1d(4, 4, 3, padding=1)
    _run(conv.eval(), (torch.randn(2, 4, 32),), maxabs_max=1e-2)


def test_upsample_variants_numeric():
    x = _x4()
    _run(_m(lambda t: F.interpolate(t, scale_factor=2, mode="nearest-exact")).eval(),
         (x,), maxabs_max=2e-3)
    _run(_m(lambda t: F.interpolate(t, scale_factor=2, mode="bicubic",
                                    align_corners=False)).eval(), (x,), maxabs_max=1e-2)
    _run(_m(lambda t: F.interpolate(t, scale_factor=2, mode="nearest")).eval(),
         (torch.randn(2, 4, 32),), maxabs_max=2e-3)


def test_pad_modes_numeric():
    x = _x2()
    _run(_m(lambda t: F.pad(t, (2, 1), mode="reflect")).eval(), (x,), maxabs_max=2e-3)
    _run(_m(lambda t: F.pad(t, (2, 1), mode="replicate")).eval(), (x,), maxabs_max=2e-3)
    _run(_m(lambda t: F.pad(t, (2, 1), mode="circular")).eval(), (x,), maxabs_max=2e-3)


def test_avg_pool_ceil_mode_numeric():
    x = torch.randn(1, 4, 16, 16)
    _run(_m(lambda t: F.avg_pool2d(t, 3, stride=2, ceil_mode=True)).eval(), (x,),
         maxabs_max=2e-3)


def test_x13_layer_cost_lowering_does_not_widen():
    """新算子不能把整段拆散：单个算子应落成 1 段全 NPU。"""
    backend = _require_npu()
    x = _x2()
    for mod in (_m(lambda t: torch.flip(t, dims=[1])).eval(),
                _m(lambda t: F.pad(t, (2, 1), mode="reflect")).eval(),
                _m(lambda t: torch.logsumexp(t, dim=-1)).eval()):
        ep = torch.export.export(mod, (x,), strict=False)
        plan = partition_exported(ep, backend=backend, cost_aware=False)
        assert len(plan.npu_segments) == 1 and not plan.fallback_nodes, plan.segments

def test_adaptive_avg_pool2d_divisible_numeric():
    """整除路径：AveragePool(kernel=H/oh) 与 adaptive 完全等价（ResNet 224→7 的主流形态）。"""
    x = torch.randn(1, 8, 32, 32)
    _run(_m(lambda t: F.adaptive_avg_pool2d(t, (4, 4))).eval(), (x,), maxabs_max=2e-3)


def test_adaptive_avg_pool2d_uneven_numeric():
    """非整除路径：箱宽不等，走逐箱 Slice + ReduceMean + Concat。"""
    x = torch.randn(2, 4, 14, 26)
    _run(_m(lambda t: F.adaptive_avg_pool2d(t, (3, 5))).eval(), (x,), maxabs_max=3e-3)


def test_adaptive_avg_pool2d_1x1_still_global():
    x = torch.randn(2, 6, 9, 11)
    _run(_m(lambda t: F.adaptive_avg_pool2d(t, 1)).eval(), (x,), maxabs_max=2e-3)
