"""X8-2：split/chunk 吸收与常量索引 index_select 的验收。"""

from __future__ import annotations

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


def _maxabs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


class _SplitHalf(nn.Module):
    def forward(self, x):
        return torch.split(x, 4, dim=-1)[1]


class _ChunkFirst(nn.Module):
    def forward(self, x):
        return torch.chunk(x, 2, dim=1)[0]


class _IndexSelect(nn.Module):
    def forward(self, x):
        return torch.index_select(x, 1, torch.tensor([0, 2]))


class _IndexSelectDynamic(nn.Module):
    def forward(self, x, idx):
        return torch.index_select(x, 1, idx)


def _run(module, args):
    backend = _require_npu()
    runner = TorchExportRunner.from_module(module, args, backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(*args)
        with torch.no_grad():
            ref = module(*args)
        assert _cos(out, ref) >= 0.9999
        assert _maxabs(out, ref) <= 5e-3
        return out, ref
    finally:
        runner.close()


def test_split_getitem_numeric():
    torch.manual_seed(0)
    _run(_SplitHalf().eval(), (torch.randn(2, 8),))


def test_chunk_getitem_numeric():
    torch.manual_seed(0)
    _run(_ChunkFirst().eval(), (torch.randn(2, 8),))


def test_index_select_const_numeric():
    torch.manual_seed(0)
    _run(_IndexSelect().eval(), (torch.randn(2, 8),))


class _MaxDimValues(nn.Module):
    def forward(self, x):
        return x.max(dim=-1).values


class _AdaptiveMaxPool(nn.Module):
    def forward(self, x):
        return torch.nn.functional.adaptive_max_pool2d(x, (1, 1))


class _Normalize(nn.Module):
    def forward(self, x):
        return torch.nn.functional.normalize(x, p=2, dim=-1)


def test_normalize_l2_numeric():
    """F.normalize 走 sqrt(sum(x^2)) 而不是 ReduceL2（vpux 对 ReduceL2 建不出图）。"""
    torch.manual_seed(0)
    _run(_Normalize().eval(), (torch.randn(4, 16),))


def test_normalize_l2_graph_all_npu():
    backend = _require_npu()
    ep = torch.export.export(_Normalize().eval(), (torch.randn(4, 16),), strict=False)
    plan = partition_exported(ep, backend=backend)
    assert all(seg.kind == "npu" for seg in plan.segments), plan.segments
    ops = [t for s in plan.segments for t in s.ir_ops]
    assert "ReduceL2" not in ops
    assert {"Mul", "ReduceSum", "Sqrt"} <= set(ops)


def test_max_dim_values_numeric():
    torch.manual_seed(0)
    _run(_MaxDimValues().eval(), (torch.randn(2, 8),))


def test_adaptive_max_pool2d_numeric():
    torch.manual_seed(0)
    _run(_AdaptiveMaxPool().eval(), (torch.randn(1, 4, 8, 8),))


def test_max_dim_indices_now_on_npu():
    """X30：max.dim 的 indices 走 ArgMax 下沉，不再回退（NPU 已有 i32 激活通道）。"""
    backend = _require_npu()

    class _Both(nn.Module):
        def forward(self, x):
            v, i = x.max(dim=-1)
            return v + i.float()

    ep = torch.export.export(_Both().eval(), (torch.randn(2, 8),), strict=False)
    plan = partition_exported(ep, backend=backend, cost_aware=False)
    npu, fb = set(plan.npu_nodes), set(plan.fallback_nodes)
    assert "getitem" in npu, plan.segments      # values 走 ReduceMax
    assert "getitem_1" in npu, plan.segments    # indices 走 ArgMax
    assert not fb, plan.segments
    ops = [t for s in plan.segments if s.kind == "npu" for t in s.ir_ops]
    assert "ArgMax" in ops and "ReduceMax" in ops, ops


def test_split_graph_has_no_split_node():
    backend = _require_npu()
    ep = torch.export.export(_SplitHalf().eval(), (torch.randn(2, 8),), strict=False)
    plan = partition_exported(ep, backend=backend)
    npu_nodes = plan.npu_nodes
    # split 节点被吸收，只剩使用的那一段 getitem（另一段是死节点也被吸收）
    assert len(npu_nodes) == 1, plan.segments
    assert not any(n.startswith("split") for n in npu_nodes), npu_nodes
    assert [t for s in plan.segments if s.kind == "npu" for t in s.ir_ops] == ["Slice"]


def test_index_select_graph_all_npu():
    backend = _require_npu()
    ep = torch.export.export(_IndexSelect().eval(), (torch.randn(2, 8),), strict=False)
    plan = partition_exported(ep, backend=backend)
    assert plan.npu_nodes == ["index_select"], plan.segments
    assert [t for s in plan.segments if s.kind == "npu" for t in s.ir_ops] == ["Gather"]


def test_index_select_dynamic_index_lowers_to_gather():
    """X22：运行时整数索引的 index_select 已下沉成 Gather（x8 时曾回退）。"""
    backend = _require_npu()
    args = (torch.randn(2, 8), torch.tensor([0, 2]))
    ep = torch.export.export(_IndexSelectDynamic().eval(), args, strict=False)
    plan = partition_exported(ep, backend=backend, cost_aware=False)
    assert not plan.fallback_nodes, plan.segments
    assert plan.npu_nodes == ["index_select"], plan.segments
    assert [t for s in plan.segments if s.kind == "npu" for t in s.ir_ops] == ["Cast", "Gather"]
    assert not plan.runtime_index_fallbacks, plan.runtime_index_fallbacks