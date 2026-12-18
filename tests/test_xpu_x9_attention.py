"""X9-1：真实 attention 掩码链在 NPU 上的端到端对拍。

SDXL / ComfyUI 的 attention 里典型形态是「float 或 length 生成 bool 掩码 → 取反 → masked_fill 成 -inf → softmax」。
X8 的数值掩码改写必须在这种真实链路里成立，而不只是玩具用例。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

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


class _MaskedAttn(nn.Module):
    """q@kᵀ → 长度掩码 masked_fill → softmax → @v，全链一条。"""

    def forward(self, q, k, v, pos):
        mask = pos < 6.0
        attn = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        attn = attn.masked_fill(~mask, -1e4)
        return attn.softmax(-1) @ v


class _ZeroMaskAttn(nn.Module):
    """ComfyUI 风格：外部 float 0/1 掩码 → `== 0` 判定 → masked_fill。"""

    def forward(self, q, k, v, mask):
        attn = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        attn = attn.masked_fill(mask == 0, -1e4)
        return attn.softmax(-1) @ v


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


def test_masked_attention_numeric():
    q, k, v = _qkv()
    pos = torch.arange(8, dtype=torch.float32)
    _run(_MaskedAttn().eval(), (q, k, v, pos))


def test_masked_attention_is_single_npu_segment():
    backend = _require_npu()
    q, k, v = _qkv()
    pos = torch.arange(8, dtype=torch.float32)
    ep = torch.export.export(_MaskedAttn().eval(), (q, k, v, pos), strict=False)
    plan = partition_exported(ep, backend=backend)
    assert len(plan.segments) == 1 and plan.segments[0].kind == "npu", plan.segments
    ops = plan.segments[0].ir_ops
    assert "Softmax" in ops and "MatMul" in ops
    assert "Select" not in ops and "Greater" not in ops and "Less" not in ops  # 没有布尔链


def test_zero_mask_attention_numeric():
    q, k, v = _qkv(seed=1)
    mask = torch.ones(1, 1, 1, 8)
    mask[..., 6:] = 0.0
    _run(_ZeroMaskAttn().eval(), (q, k, v, mask))


def test_zero_mask_attention_graph_on_npu():
    backend = _require_npu()
    q, k, v = _qkv(seed=1)
    mask = torch.ones(1, 1, 1, 8)
    ep = torch.export.export(_ZeroMaskAttn().eval(), (q, k, v, mask), strict=False)
    plan = partition_exported(ep, backend=backend, cost_aware=False)
    assert "softmax" in set(plan.npu_nodes), plan.segments
    assert all(seg.kind == "npu" for seg in plan.segments), plan.segments


def test_mask_escaping_as_bool_still_falls_back():
    """同一套掩码逻辑，一旦把 bool 当返回值用就必须回退。"""
    backend = _require_npu()

    class _Escape(nn.Module):
        def forward(self, q, k, v, pos):
            mask = pos < 6.0
            attn = q @ k.transpose(-2, -1)
            filled = attn.masked_fill(~mask, -1e4)
            return filled.softmax(-1) @ v, mask

    q, k, v = _qkv()
    pos = torch.arange(8, dtype=torch.float32)
    ep = torch.export.export(_Escape().eval(), (q, k, v, pos), strict=False)
    plan = partition_exported(ep, backend=backend, cost_aware=False)
    fb = set(plan.fallback_nodes)
    assert "lt" in fb or "logical_not" in fb, plan.segments