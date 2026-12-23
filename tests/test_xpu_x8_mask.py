"""X8-1：数值掩码链路（where / masked_fill / 比较类）在真实 NPU 上的验收。

背景：vpux 建不出布尔链（``Greater/Equal/Select`` 凑一起编译失败），所以掩码
在 NPU 上以 0/1 数值表示。只有当布尔值不逃逸（不是图输出、消费者全是
where/masked_fill）时才允许这样改写，其余情况必须老实回退。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.torch_export import (  # noqa: E402
    TorchExportRunner,
    partition_exported,
)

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


def _run(module, args, *, cos_min=0.9999, maxabs_max=5e-3):
    backend = _require_npu()
    runner = TorchExportRunner.from_module(module, args, backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(*args)
        with torch.no_grad():
            ref = module(*args)
        assert _cos(out, ref) >= cos_min
        assert _maxabs(out, ref) <= maxabs_max
        return out, ref, runner
    finally:
        runner.close()


class _WhereScalar(nn.Module):
    def forward(self, x):
        return torch.where(x > 0, x, torch.zeros_like(x))


class _MaskedFill(nn.Module):
    def forward(self, x):
        return x.masked_fill(x < 0, -1.0)


class _WhereTensor(nn.Module):
    def forward(self, x, y):
        return torch.where(x > y, x, y)


class _WhereGe(nn.Module):
    def forward(self, x):
        return torch.where(x >= 0.5, x, torch.zeros_like(x))


class _BoolOutput(nn.Module):
    def forward(self, x):
        return x > 0


class _BoolInputMask(nn.Module):
    def forward(self, x, mask):
        return torch.where(mask, x, torch.zeros_like(x))


def test_where_scalar_numeric():
    torch.manual_seed(0)
    _run(_WhereScalar().eval(), (torch.randn(8, 8),))


def test_masked_fill_numeric():
    torch.manual_seed(0)
    _run(_MaskedFill().eval(), (torch.randn(8, 8),))


def test_where_tensor_numeric():
    torch.manual_seed(0)
    _run(_WhereTensor().eval(), (torch.randn(8, 8), torch.randn(8, 8)))


def test_where_ge_numeric():
    torch.manual_seed(0)
    x = torch.randn(8, 8)
    # 让一半元素跨过阈值，保证两条分支都被真实走到
    x[:4] = x[:4].abs() + 0.5
    x[4:] = -x[4:].abs()
    _run(_WhereGe().eval(), (x,))


def test_mask_graph_is_fully_on_npu():
    backend = _require_npu()
    torch.manual_seed(0)
    ep = torch.export.export(_MaskedFill().eval(), (torch.randn(8, 8),), strict=False)
    plan = partition_exported(ep, backend=backend)
    npu_nodes = [n for seg in plan.segments if seg.kind == "npu" for n in seg.node_names]
    assert len(npu_nodes) == 2, plan.segments
    assert "npu" in [seg.kind for seg in plan.segments]


def test_bool_graph_output_falls_back():
    """布尔值作为图输出必须回退：NPU 侧没有 i1，不能拿 0/1 冒充 bool。"""
    from npux.frontend.aten_lowering import LoweringUnsupported, lower_aten

    backend = _require_npu()
    torch.manual_seed(0)
    ep = torch.export.export(_BoolOutput().eval(), (torch.randn(8, 8),), strict=False)
    plan = partition_exported(ep, backend=backend, cost_aware=False)
    assert all(seg.kind == "fallback" for seg in plan.segments), plan.segments
    gt = next(n for n in ep.graph.nodes if "gt" in str(n.target))
    with pytest.raises(LoweringUnsupported, match="bool"):
        lower_aten(gt, {})


def test_bool_placeholder_mask_falls_back():
    """Z29：外部 bool 掩码输入被标记为数值 0/1 掩码，where 走全 NPU 零编译路径。"""
    backend = _require_npu()
    torch.manual_seed(0)
    args = (torch.randn(8, 8), torch.rand(8, 8) > 0.5)
    ep = torch.export.export(_BoolInputMask().eval(), args, strict=False)
    plan = partition_exported(ep, backend=backend, cost_aware=False)
    where = next(n for n in ep.graph.nodes if "where" in str(n.target)).name
    assert where in set(plan.npu_nodes), plan.segments
    assert where not in set(plan.fallback_nodes), plan.segments
    assert all(seg.kind == "npu" for seg in plan.segments), plan.segments


def test_mask_pruning_keeps_consistency():
    """掩码与其消费者必须同进同出：绝不允许「掩码上 NPU、where 回落」的混搭。"""
    backend = _require_npu()
    torch.manual_seed(0)

    class _Tiny(nn.Module):
        def forward(self, x):
            return torch.sin(torch.where(x > 0, x, torch.zeros_like(x)))

    ep = torch.export.export(_Tiny().eval(), (torch.randn(4, 4),), strict=False)
    for cost_aware in (True, False):
        plan = partition_exported(ep, backend=backend, cost_aware=cost_aware)
        on_npu = set(plan.npu_nodes)
        fallback = set(plan.fallback_nodes)
        gt = next(n for n in ep.graph.nodes if "gt" in str(n.target)).name
        where = next(n for n in ep.graph.nodes if "where" in str(n.target)).name
        assert (gt in on_npu) == (where in on_npu), (cost_aware, plan.segments)
        assert (gt in fallback) == (where in fallback), (cost_aware, plan.segments)