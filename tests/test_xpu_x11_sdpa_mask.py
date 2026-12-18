"""X11：SDPA 的 causal 与 attn_mask 下沉到 NPU。

LLM / DiT 里最常见的两种衰减是 `is_causal=True` 和显式加性掩码；
之前一律回退。现在 causal 折成常量下三角偏置，bool 掩码折成 -1e4 数值偏置。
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
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


class _CausalSDPA(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


class _FloatMaskSDPA(nn.Module):
    def forward(self, q, k, v, mask):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class _BoolMaskSDPA(nn.Module):
    """LLM 常见形态：位置比较直接当 attn_mask（True=可见）。"""

    def forward(self, q, k, v):
        seq = q.shape[-2]
        pos = torch.arange(seq, dtype=torch.float32)
        mask = pos[:, None] >= pos[None, :]
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def _run(module, args, *, cos_min=0.9999, maxabs_max=5e-3):
    backend = _require_npu()
    runner = TorchExportRunner.from_module(module, args, backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(*args)
        with torch.no_grad():
            ref = module(*args)
        assert _cos(out, ref) >= cos_min
        assert float((out.float() - ref.float()).abs().max()) <= maxabs_max
        return out, ref, runner
    finally:
        runner.close()


def _qkv(seq: int = 8, heads: int = 2, dim: int = 8, seed: int = 0):
    torch.manual_seed(seed)
    return tuple(torch.randn(1, heads, seq, dim) for _ in range(3))


def test_causal_sdpa_numeric():
    q, k, v = _qkv(seq=16)
    _run(_CausalSDPA().eval(), (q, k, v))


def test_causal_sdpa_is_single_npu_segment():
    backend = _require_npu()
    q, k, v = _qkv(seq=16)
    ep = torch.export.export(_CausalSDPA().eval(), (q, k, v), strict=False)
    plan = partition_exported(ep, backend=backend, cost_aware=False)
    assert len(plan.segments) == 1 and plan.segments[0].kind == "npu", plan.segments
    ops = plan.segments[0].ir_ops
    assert "Softmax" in ops and "MatMul" in ops
    assert "Select" not in ops and "Greater" not in ops


def test_float_mask_sdpa_numeric():
    q, k, v = _qkv(seed=1)
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., 6:] = -1e4
    _run(_FloatMaskSDPA().eval(), (q, k, v, mask))


def test_bool_mask_sdpa_numeric():
    q, k, v = _qkv(seq=16, seed=2)
    _run(_BoolMaskSDPA().eval(), (q, k, v))


def test_bool_mask_sdpa_graph_on_npu():
    backend = _require_npu()
    q, k, v = _qkv(seq=16, seed=2)
    ep = torch.export.export(_BoolMaskSDPA().eval(), (q, k, v), strict=False)
    plan = partition_exported(ep, backend=backend, cost_aware=False)
    assert all(seg.kind == "npu" for seg in plan.segments), plan.segments


def test_causal_with_mask_rejected():
    backend = _require_npu()

    class _Both(nn.Module):
        def forward(self, q, k, v, mask):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=True)

    q, k, v = _qkv()
    mask = torch.zeros(1, 1, 8, 8)
    with pytest.raises(Exception):
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=True)
    with pytest.raises(Exception):
        torch.export.export(_Both().eval(), (q, k, v, mask), strict=False)


class _CmpMask(nn.Module):
    """把六种比较直接当掩码用，验证 ge/le 的极性没被写反。"""

    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, a, t, x):
        return torch.where(self.op(a, t), x, torch.zeros_like(x))


@pytest.mark.parametrize("name,op", [
    ("gt", torch.gt), ("ge", torch.ge), ("lt", torch.lt),
    ("le", torch.le), ("eq", torch.eq), ("ne", torch.ne),
])
def test_compare_polarity(name, op):
    # 用四分之一刻度网格，保证六种比较都同时命中「相等 / 大于 / 小于」三种情形
    grid = (torch.arange(16, dtype=torch.float32) / 4.0)
    a = grid.reshape(1, 16)
    t = grid.reshape(16, 1)
    x = torch.arange(256, dtype=torch.float32).reshape(16, 16) / 8.0
    out, ref, _ = _run(_CmpMask(op).eval(), (a, t, x))
    assert torch.equal((out > 0.5), (ref > 0.5)), name