"""Z29 边界算子收敛回归。

覆盖 nan_to_num、index_reduce、grid_sample (2D/3D × 插值 × padding × align)、
FFT/STFT 实数矩阵复写（rfft/irfft/stft + real/imag/abs/view_as_real）、
外部 bool placeholder 掩码、以及直接 bfloat16 输入/权重边界提升。

全部经 ``TorchExportRunner(zero_compile=True)`` 走零编译 NPU 实跑，断言
``compile_calls == 0``、无 fallback 段，并与 eager 数值对拍。
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")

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


def _to_np(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().float().numpy()
    return np.asarray(v)


def _run_case(fn, *args, atol=6e-3):
    mod = _Fn(fn).eval()
    with torch.no_grad():
        ref = fn(*args)
    from npux.frontend.torch_export import TorchExportRunner

    runner = TorchExportRunner.from_module(mod, args, zero_compile=True, strict=False)
    assert runner.degraded is False, runner.degrade_reason
    try:
        with torch.no_grad():
            out = runner.run(*args)
        zr = runner.summary()["zero_runtime"]
        assert zr["compile_calls"] == 0
        assert zr["fallback_segments"] == []
        assert zr["coverage"] == 1.0
    finally:
        runner.close()
    a = _to_np(ref)
    b = _to_np(out)
    assert a.shape == b.shape, f"shape mismatch ref={a.shape} out={b.shape}"
    assert np.allclose(a, b, atol=atol), f"maxerr={np.max(np.abs(a - b))}"
    return out


def test_nan_to_num():
    x = torch.tensor([1.0, float("nan"), float("inf"), float("-inf"), 2.0, -0.0]).reshape(2, 3)
    _run_case(lambda t: torch.nan_to_num(t), x, atol=0.0)
    _run_case(
        lambda t: torch.nan_to_num(t, nan=1.5, posinf=10.0, neginf=-10.0),
        x,
        atol=0.0,
    )
    _run_case(lambda t: (t := t.clone()).nan_to_num_(), x, atol=0.0)


@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("red", ["prod", "mean", "amax", "amin"])
@pytest.mark.parametrize("inc", [True, False])
def test_index_reduce(dim, red, inc):
    torch.manual_seed(2901)
    a = torch.randn(3, 4)
    src = torch.randn(4, 4) if dim == 0 else torch.randn(3, 4)
    idx = torch.tensor([0, 2, 0, 0])
    _run_case(
        lambda a, i, s: a.index_reduce(dim, i, s, red, include_self=inc),
        a, idx, src,
        atol=6e-3,
    )


@pytest.mark.parametrize("mode", ["bilinear", "nearest", "bicubic"])
@pytest.mark.parametrize("pad", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("align", [False, True])
def test_grid_sample_2d(mode, pad, align):
    torch.manual_seed(2902)
    x = torch.randn(2, 3, 5, 7)
    g = torch.rand(2, 4, 6, 2) * 2.6 - 1.3
    _run_case(
        lambda x, g: F.grid_sample(x, g, mode=mode, padding_mode=pad, align_corners=align),
        x, g,
        atol=6e-3,
    )


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("pad", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("align", [False, True])
def test_grid_sample_3d(mode, pad, align):
    torch.manual_seed(2903)
    x = torch.randn(1, 2, 4, 5, 6)
    g = torch.rand(1, 3, 4, 5, 3) * 2.6 - 1.3
    _run_case(
        lambda x, g: F.grid_sample(x, g, mode=mode, padding_mode=pad, align_corners=align),
        x, g,
        atol=6e-3,
    )


def test_external_bool_placeholder_mask():
    torch.manual_seed(2904)
    x = torch.randn(4, 5)
    m = torch.rand(4, 5) > 0.5
    _run_case(lambda a, mask: a.masked_fill(mask, -1.0), x, m, atol=4e-3)
    _run_case(
        lambda a, mask: torch.where(mask, a, torch.zeros_like(a)),
        x, m,
        atol=4e-3,
    )


@pytest.mark.parametrize("norm", [None, "backward", "forward", "ortho"])
def test_rfft_real_norms(norm):
    torch.manual_seed(2905)
    x = torch.randn(2, 6) * 0.8
    _run_case(lambda t: torch.fft.rfft(t, dim=-1, norm=norm).real, x, atol=1.5e-2)
    _run_case(lambda t: torch.fft.rfft(t, n=8, dim=-1, norm=norm).real, x, atol=1.5e-2)
    _run_case(lambda t: torch.fft.rfft(t, n=4, dim=-1, norm=norm).real, x, atol=1.5e-2)


def test_rfft_consumers_and_dims():
    torch.manual_seed(2906)
    x = torch.randn(2, 6) * 0.8
    _run_case(lambda t: torch.fft.rfft(t, dim=-1).imag, x, atol=1.5e-2)
    _run_case(lambda t: torch.fft.rfft(t, dim=-1).abs(), x, atol=1.5e-2)
    _run_case(lambda t: torch.fft.rfft(t, dim=0).real, x, atol=1.5e-2)
    _run_case(lambda t: torch.view_as_real(torch.fft.rfft(t, dim=-1)), x, atol=1.5e-2)
    y = torch.randn(3, 5, 7) * 0.8
    _run_case(lambda t: torch.fft.rfft(t, dim=1, n=9).real, y, atol=2e-2)


@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
def test_irfft_norms_pad_trim(norm):
    torch.manual_seed(2907)
    x = torch.randn(2, 6) * 0.8
    _run_case(
        lambda t: torch.fft.irfft(torch.fft.rfft(t, dim=-1), n=6, dim=-1, norm=norm),
        x, atol=1.5e-2,
    )
    _run_case(
        lambda t: torch.fft.irfft(torch.fft.rfft(t, dim=-1), n=10, dim=-1, norm=norm),
        x, atol=1.5e-2,
    )
    _run_case(
        lambda t: torch.fft.irfft(torch.fft.rfft(t, n=8, dim=-1), n=6, dim=-1, norm=norm),
        x, atol=1.5e-2,
    )


def test_irfft_dim0():
    torch.manual_seed(2908)
    x = torch.randn(2, 6) * 0.8
    _run_case(
        lambda t: torch.fft.irfft(torch.fft.rfft(t, dim=0), dim=0),
        x, atol=1.5e-2,
    )


def test_stft_variants():
    torch.manual_seed(2909)
    x = torch.randn(2, 6) * 0.8
    for norm in (False, True):
        _run_case(
            lambda t, n=norm: torch.stft(
                t, n_fft=4, hop_length=2, return_complex=True, normalized=n
            ).real,
            x, atol=1.5e-2,
        )
    win = torch.hann_window(4)
    _run_case(
        lambda t: torch.stft(t, n_fft=4, hop_length=2, window=win, return_complex=True).real,
        x, atol=1.5e-2,
    )
    _run_case(
        lambda t: torch.stft(t, n_fft=4, hop_length=2, window=win, return_complex=True).imag,
        x, atol=1.5e-2,
    )
    _run_case(
        lambda t: torch.stft(t, n_fft=4, hop_length=2, window=win, return_complex=True).abs(),
        x, atol=1.5e-2,
    )
    _run_case(
        lambda t: torch.stft(
            t, n_fft=4, hop_length=2, window=win, onesided=False, return_complex=True
        ).real,
        x, atol=2e-2,
    )
    _run_case(
        lambda t: torch.stft(
            t, n_fft=4, hop_length=2, center=False, return_complex=True
        ).real,
        x, atol=1.5e-2,
    )
    win3 = torch.hann_window(3)
    _run_case(
        lambda t: torch.stft(
            t, n_fft=4, hop_length=2, win_length=3, window=win3, return_complex=True
        ).real,
        x, atol=1.5e-2,
    )


def test_complex_fft_direct_output_explicit_fallback_boundary():
    """复数结果直接作为图输出时不做矩阵复写，保留显式 fallback 节点。"""
    from npux.frontend.torch_export import TorchExportRunner

    torch.manual_seed(2911)
    x = torch.randn(2, 6)
    mod = _Fn(lambda t: torch.fft.rfft(t, dim=-1)).eval()
    with torch.no_grad():
        ref = mod(x)
    runner = TorchExportRunner.from_module(mod, (x,), zero_compile=True, strict=False)
    try:
        assert runner.degraded is False, runner.degrade_reason
        assert runner.plan.fallback_nodes, "复数直接输出应保留显式 fallback 节点"
        with torch.no_grad():
            out = runner.run(x)
        assert out.shape == ref.shape
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    finally:
        runner.close()


def test_direct_bf16_input_boundary():
    from npux.frontend.torch_export import TorchExportRunner

    torch.manual_seed(2910)
    mod = nn.Linear(16, 8).to(torch.bfloat16).eval()
    x = (torch.randn(3, 16) * 0.5).to(torch.bfloat16)
    with torch.no_grad():
        ref = mod(x)
    runner = TorchExportRunner.from_module(mod, (x,), zero_compile=True, strict=False)
    try:
        assert runner.degraded is False, runner.degrade_reason
        with torch.no_grad():
            out = runner.run(x)
        zr = runner.summary()["zero_runtime"]
        assert zr["compile_calls"] == 0
        assert zr["fallback_segments"] == []
        assert out.dtype == torch.bfloat16
        assert float((out.float() - ref.float()).detach().abs().max()) < 0.03
    finally:
        runner.close()

    xr = torch.tensor([1e5, -3e5, 1e-9, 0.0, 42.5], dtype=torch.bfloat16)
    mod2 = _Fn(lambda t: t * 2.0).eval()
    with torch.no_grad():
        ref2 = mod2(xr)
    runner2 = TorchExportRunner.from_module(mod2, (xr,), zero_compile=True, strict=False)
    try:
        with torch.no_grad():
            out2 = runner2.run(xr)
        zr2 = runner2.summary()["zero_runtime"]
        assert zr2["fallback_segments"] == []
        assert out2.dtype == torch.bfloat16
        assert torch.equal(out2, ref2)
    finally:
        runner2.close()