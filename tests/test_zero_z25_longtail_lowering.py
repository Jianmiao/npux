"""Z25 缺失 ATen 算子族与长尾补齐回归。

覆盖累积/统计、几何/索引、线代/距离、搜索、视觉/自适应池化等第一批
组合式 lowering（全部复用既有 68 个 IR 算子，不新增固定 shape 内核）。
全部通过 ``TorchExportRunner(zero_compile=True)`` 走 NPU 零编译实跑，
断言 ``compile_calls==0``、无 fallback 段，并与 eager 输出数值/整数对拍。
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
        return v.detach().cpu().numpy()
    return np.asarray(v)


def _run_case(fn, *args, int_exact=False, atol=4e-3, rtol=0.0):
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
    finally:
        runner.close()

    refs = ref if isinstance(ref, (tuple, list)) else [ref]
    outs = out if isinstance(out, (tuple, list)) else [out]
    assert len(refs) == len(outs)
    for ref_i, out_i in zip(refs, outs):
        a = _to_np(ref_i)
        b = _to_np(out_i)
        if a.shape != b.shape:
            # 既有运行时约定：0D 标量输出落成 shape (1,)；数值仍逐元素对拍。
            assert a.size == 1 and b.size == 1 and (a.ndim == 0 or b.ndim == 0), (
                f"shape mismatch ref={a.shape} out={b.shape}"
            )
            a = a.reshape(-1)
            b = b.reshape(-1)
        if int_exact or np.issubdtype(a.dtype, np.integer):
            assert np.array_equal(a.astype(np.int64), b.astype(np.int64))
        else:
            af = a.astype(np.float64)
            bf = b.astype(np.float64)
            assert np.allclose(af, bf, atol=atol, rtol=rtol)


def test_cumulative_ops_zero_compile():
    torch.manual_seed(2501)
    x = torch.randn(2, 5, 6)
    _run_case(lambda t: torch.cumprod(t, -1), x)
    _run_case(lambda t: torch.cumprod(t, 1), x)
    _run_case(lambda t: torch.cumprod(t, 0), torch.tensor([2.0, 0.0, -3.0, 5.0]))

    ties = torch.tensor(
        [[1.0, 3.0, 3.0, 2.0, 5.0, 5.0], [2.0, 2.0, 1.0, 4.0, 0.0, 6.0]]
    )
    _run_case(lambda t: torch.cummax(t, -1).values, ties)
    # torch 语义：并列最大值取最后一次出现的下标（tie-last）。
    _run_case(lambda t: torch.cummax(t, -1).indices, ties, int_exact=True)
    _run_case(lambda t: torch.cummax(t, 0).values, x)
    _run_case(lambda t: torch.cummax(t, 1).indices, x, int_exact=True)
    _run_case(lambda t: torch.cummax(t, 0).values, torch.tensor([3.0, 1.0, 4.0, 1.0]))

    _run_case(lambda t: torch.logcumsumexp(t, -1), x)
    _run_case(lambda t: torch.logcumsumexp(t, 1), x)
    _run_case(lambda t: torch.logcumsumexp(t * 20.0, -1), x, atol=0.04)


def test_var_mean_zero_compile():
    torch.manual_seed(2502)
    x = torch.randn(2, 5, 6)
    _run_case(lambda t: torch.var_mean(t, -1)[0], x)
    _run_case(lambda t: torch.var_mean(t, -1)[1], x)
    _run_case(lambda t: torch.var_mean(t, 1, keepdim=True)[0], x)
    _run_case(lambda t: torch.var_mean(t, -1, unbiased=False)[1], x)


def test_trapezoid_gradient_zero_compile():
    torch.manual_seed(2503)
    x = torch.randn(2, 5, 6)
    _run_case(lambda t: torch.trapezoid(t, dim=-1), x)
    _run_case(lambda t: torch.trapezoid(t, dx=2.0, dim=1), x)
    _run_case(lambda t, c: torch.trapezoid(t, x=c, dim=-1), x, torch.linspace(0, 2, 6))
    _run_case(lambda t: torch.gradient(t, dim=-1)[0], x)
    _run_case(lambda t: torch.gradient(t, spacing=2.0, dim=1)[0], x)
    _run_case(lambda t: torch.gradient(t, dim=-1, edge_order=2)[0], x)
    _run_case(lambda t: torch.gradient(t, spacing=0.5, dim=0, edge_order=2)[0], torch.randn(7))


def test_diagonal_diag_embed_zero_compile():
    torch.manual_seed(2504)
    m = torch.randn(2, 4, 5)
    _run_case(lambda t: torch.diagonal(t), m)
    _run_case(lambda t: torch.diagonal(t, offset=1, dim1=-2, dim2=-1), m)
    _run_case(lambda t: torch.diagonal(t, offset=-1, dim1=1, dim2=0), torch.randn(2, 4, 5))
    _run_case(lambda t: torch.diag_embed(t), torch.randn(4))
    _run_case(lambda t: torch.diag_embed(t, offset=1), torch.randn(2, 4))
    _run_case(lambda t: torch.diag_embed(t, offset=-2), torch.randn(2, 3, 4))


def test_dot_ger_tensordot_zero_compile():
    torch.manual_seed(2505)
    _run_case(lambda a, b: torch.dot(a, b), torch.randn(7), torch.randn(7))
    _run_case(lambda a, b: torch.ger(a, b), torch.randn(4), torch.randn(6))
    _run_case(
        lambda a, b: torch.tensordot(a, b, dims=([1], [0])),
        torch.randn(3, 4),
        torch.randn(4, 5),
    )
    _run_case(
        lambda a, b: torch.tensordot(a, b, dims=([2, 0], [1, 3])),
        torch.randn(2, 3, 4),
        torch.randn(5, 4, 6, 2),
    )
    _run_case(
        lambda a, b: torch.tensordot(a, b, dims=([], [])),
        torch.randn(2, 3),
        torch.randn(4),
    )


def test_cdist_pdist_zero_compile():
    torch.manual_seed(2506)
    a = torch.randn(3, 4)
    b = torch.randn(5, 4)
    _run_case(lambda x, y: torch.cdist(x, y), a, b)
    _run_case(lambda x, y: torch.cdist(x, y, p=1.0), a, b)
    _run_case(lambda x, y: torch.cdist(x, y, p=float("inf")), a, b)
    _run_case(
        lambda x, y: torch.cdist(x, y), torch.randn(2, 3, 4), torch.randn(2, 5, 4)
    )
    _run_case(lambda x: torch.pdist(x), torch.randn(4, 3))


def test_searchsorted_bucketize_zero_compile():
    seq = torch.tensor([1.0, 2.0, 2.0, 4.0, 7.0])
    vals = torch.tensor([[0.5, 2.0, 5.0, 9.0], [1.0, 3.0, 4.0, 7.0]])
    _run_case(lambda s, v: torch.searchsorted(s, v), seq, vals, int_exact=True)
    _run_case(
        lambda s, v: torch.searchsorted(s, v, right=True), seq, vals, int_exact=True
    )
    _run_case(lambda v, s: torch.bucketize(v, s), vals, seq, int_exact=True)
    _run_case(
        lambda v, s: torch.bucketize(v, s, right=True), vals, seq, int_exact=True
    )


def test_take_along_dim_zero_compile():
    torch.manual_seed(2507)
    ta_x = torch.randn(2, 3, 5)
    ta_i = torch.tensor(
        [[[0, 2], [1, 3], [4, 0]], [[1, 1], [2, 0], [3, 4]]], dtype=torch.int64
    )
    _run_case(lambda a, i: torch.take_along_dim(a, i, dim=-1), ta_x, ta_i)
    _run_case(
        lambda a, i: torch.take_along_dim(a, i, dim=1),
        ta_x,
        torch.tensor([[[0, 1, 2, 0, 1]], [[2, 0, 1, 1, 0]]], dtype=torch.int64),
    )
    _run_case(
        lambda a, i: torch.take_along_dim(a.reshape(-1), i),
        ta_x,
        torch.tensor([0, 5, 10, 29], dtype=torch.int64),
    )


def test_pixel_channel_shuffle_zero_compile():
    torch.manual_seed(2508)
    _run_case(lambda t: F.pixel_unshuffle(t, 2), torch.randn(2, 3, 8, 6))
    _run_case(lambda t: F.pixel_unshuffle(t, 3), torch.randn(2, 2, 6, 9))
    # 非方形空间维，覆盖通用 rest 轴 Transpose perm 生成。
    _run_case(lambda t: torch.channel_shuffle(t, 4), torch.randn(2, 8, 4, 5))


def test_upsample_trilinear_affine_grid_zero_compile():
    torch.manual_seed(2509)
    _run_case(
        lambda t: F.interpolate(
            t, size=(5, 13, 15), mode="trilinear", align_corners=False
        ),
        torch.randn(2, 3, 4, 8, 8),
    )
    img = torch.randn(2, 3, 8, 6)
    theta = torch.tensor(
        [[[1.0, 0.2, 0.1], [0.0, 1.0, -0.2]]] * 2, dtype=torch.float32
    )
    _run_case(
        lambda t, th: F.affine_grid(th, list(t.shape), align_corners=False), img, theta
    )
    _run_case(
        lambda t, th: F.affine_grid(th, list(t.shape), align_corners=True), img, theta
    )
    vol = torch.randn(2, 3, 4, 6, 6)
    theta3 = torch.tensor(
        [[[1.0, 0.0, 0.0, 0.1], [0.0, 1.0, 0.0, -0.1], [0.0, 0.0, 1.0, 0.2]]] * 2,
        dtype=torch.float32,
    )
    _run_case(
        lambda t, th: F.affine_grid(th, list(t.shape), align_corners=False), vol, theta3
    )
    _run_case(
        lambda t, th: F.affine_grid(th, list(t.shape), align_corners=True), vol, theta3
    )


def test_adaptive_max_pool_zero_compile():
    torch.manual_seed(2510)
    _run_case(lambda t: F.adaptive_max_pool1d(t, 4), torch.randn(2, 4, 9))
    _run_case(
        lambda t: F.adaptive_max_pool1d(t, 4, return_indices=True)[1],
        torch.randn(2, 4, 9),
        int_exact=True,
    )
    _run_case(lambda t: F.adaptive_max_pool1d(t, 3), torch.randn(3, 10))
    _run_case(lambda t: F.adaptive_max_pool2d(t, (3, 3)), torch.randn(2, 3, 8, 8))
    _run_case(
        lambda t: F.adaptive_max_pool2d(t, (3, 4), return_indices=True)[1],
        torch.randn(2, 3, 7, 5),
        int_exact=True,
    )
    _run_case(lambda t: F.adaptive_max_pool2d(t, (4, 2)), torch.randn(2, 3, 9, 7))
    _run_case(
        lambda t: F.adaptive_max_pool3d(t, (2, 2, 3)), torch.randn(2, 2, 4, 5, 7)
    )
    _run_case(
        lambda t: F.adaptive_max_pool3d(t, (2, 2, 2), return_indices=True)[1],
        torch.randn(2, 2, 4, 5, 6),
        int_exact=True,
    )