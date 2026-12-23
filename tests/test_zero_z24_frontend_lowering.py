"""Z24 前端 ATen lowering 回归：RNN 通用分解、vmap batch-dim 显式化、grouped_mm_fallback。

全部走 ``TorchExportRunner.from_module(zero_compile=True)``，断言零编译
（``compile_calls==0``）、无 fallback 段，并与 eager 输出数值对拍。
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(KDIR, "manifest.json")),
    reason="未发现 artifacts/zero_kernels/manifest.json",
)


def _cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class _PackedLSTM(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.rnn = nn.LSTM(**kw)

    def forward(self, x):
        out, (h, c) = self.rnn(x)
        return torch.cat([out.reshape(-1), h.reshape(-1), c.reshape(-1)], dim=0)


class _PackedGRU(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.rnn = nn.GRU(**kw)

    def forward(self, x):
        out, h = self.rnn(x)
        return torch.cat([out.reshape(-1), h.reshape(-1)], dim=0)


def _run_and_check(module, args, *, maxabs_tol=3e-3):
    from npux.frontend.torch_export import TorchExportRunner

    module.eval()
    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(module, args, zero_compile=True, strict=False)
    assert runner.degraded is False, runner.degrade_reason
    with torch.no_grad():
        out = runner.run(*args)
    summary = runner.summary()
    zr = summary["zero_runtime"]
    assert zr["compile_calls"] == 0
    assert zr["fallback_segments"] == []
    assert out.shape == ref.shape
    assert _cos(out.detach().numpy(), ref.detach().numpy()) > 0.9999
    assert float((out - ref).abs().max()) < maxabs_tol
    runner.close()
    return out


@pytest.mark.parametrize(
    "input_size,hidden,seq,batch,kw",
    [
        (5, 4, 3, 2, dict(bias=True, batch_first=True, bidirectional=False, num_layers=1)),
        (5, 4, 3, 2, dict(bias=False, batch_first=False, bidirectional=False, num_layers=1)),
        (3, 4, 4, 2, dict(bias=True, batch_first=True, bidirectional=True, num_layers=2)),
        (3, 4, 5, 1, dict(bias=True, batch_first=False, bidirectional=False, num_layers=2)),
    ],
)
def test_lstm_general_decomposition_zero_compile(input_size, hidden, seq, batch, kw):
    torch.manual_seed(2400 + seq + batch + hidden)
    mod = _PackedLSTM(input_size=input_size, hidden_size=hidden, **kw)
    shape = (batch, seq, input_size) if kw["batch_first"] else (seq, batch, input_size)
    _run_and_check(mod, (torch.randn(*shape),))


@pytest.mark.parametrize(
    "input_size,hidden,seq,batch,kw",
    [
        (5, 4, 3, 2, dict(bias=True, batch_first=True, bidirectional=False, num_layers=1)),
        (5, 4, 3, 2, dict(bias=False, batch_first=False, bidirectional=False, num_layers=1)),
        (3, 4, 4, 2, dict(bias=True, batch_first=True, bidirectional=True, num_layers=2)),
        (3, 4, 5, 1, dict(bias=True, batch_first=False, bidirectional=False, num_layers=2)),
    ],
)
def test_gru_general_decomposition_zero_compile(input_size, hidden, seq, batch, kw):
    torch.manual_seed(2500 + seq + batch + hidden)
    mod = _PackedGRU(input_size=input_size, hidden_size=hidden, **kw)
    shape = (batch, seq, input_size) if kw["batch_first"] else (seq, batch, input_size)
    _run_and_check(mod, (torch.randn(*shape),))


class _VmapElementwise(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

    def forward(self, a, b, c):
        return torch.vmap(
            lambda x, y, z: (x * y + x / (z + 2.0)).tanh(),
            in_dims=(self.in_dim, self.in_dim, self.in_dim),
            out_dims=self.out_dim,
        )(a, b, c)


@pytest.mark.parametrize("in_dim,out_dim", [(0, 0), (1, 0), (2, 1), (0, 3)])
def test_vmap_batch_dim_explicit_zero_compile(in_dim, out_dim):
    torch.manual_seed(2610 + in_dim * 10 + out_dim)
    a = torch.randn(3, 4, 5, 6)
    b = torch.randn(3, 4, 5, 6)
    c = torch.rand(3, 4, 5, 6) + 0.5
    _run_and_check(_VmapElementwise(in_dim, out_dim), (a, b, c))


class _GroupedMMFallback(nn.Module):
    def forward(self, x, w, offs):
        return torch.ops.transformers.grouped_mm_fallback(x, w, offs=offs)


@pytest.mark.parametrize(
    "S,E,Din,Dout,offs",
    [
        (7, 3, 5, 4, [2, 2, 7]),
        (5, 4, 6, 3, [0, 1, 5, 5]),
    ],
)
def test_grouped_mm_fallback_zero_compile(S, E, Din, Dout, offs):
    pytest.importorskip("transformers.integrations.moe")
    torch.manual_seed(2700 + S + E)
    x = torch.randn(S, Din)
    w = torch.randn(E, Din, Dout)
    offs_t = torch.tensor(offs, dtype=torch.int32)
    _run_and_check(_GroupedMMFallback(), (x, w, offs_t), maxabs_tol=5e-3)