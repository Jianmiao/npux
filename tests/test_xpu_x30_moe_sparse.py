"""X30：分组路由 MoE / sparsemixer / MLA-MoE 稀疏层全 NPU + scatter/max.dim 微图测试。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.torch_export import TorchExportRunner  # noqa: E402

torch.set_num_threads(1)

CASES = [
    "glm4_moe_sparse", "exaone_moe_sparse", "solar_open_sparse",
    "deepseek_v2_sparse", "mistral4_sparse", "ernie45_moe_sparse", "phimoe_sparse",
]


def _require_npu():
    from npux.backends.npu import NpuBackend

    backend = NpuBackend()
    if not backend.available():
        pytest.skip("NPU 不可用")
    return backend


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a @ b) / (denom + 1e-12))


def _build_case(name: str):
    path = ROOT / "bench" / "x30_decoder_sweep.py"
    spec = importlib.util.spec_from_file_location("x30_decoder_sweep", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.build_cases())[name]()


def _run_all_npu(module, args):
    backend = _require_npu()
    runner = TorchExportRunner.from_module(
        module, args, backend=backend, dtype="float16", fallback_device="cpu",
        compile_cache=False,
    )
    try:
        runner.compile()
        assert not runner.degraded, runner.degrade_reason
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, {
            k: v.splitlines()[0] for k, v in runner.compile_errors.items()
        }
        assert len(runner.plan.segments) == 1, [s.kind for s in runner.plan.segments]
        return runner.run(*args)
    finally:
        runner.close()


@pytest.mark.parametrize("name", CASES)
def test_x30_moe_sparse_case_all_npu(name: str):
    torch.manual_seed(0)
    module, args = _build_case(name)
    with torch.no_grad():
        ref = module(*args)
    out = _run_all_npu(module, args)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    cos = _cos(out, ref)
    maxabs = float((out.float() - ref.float()).abs().max())
    scale = max(float(ref.abs().max()), 1e-6)
    assert cos >= 0.9999, (name, cos)
    assert maxabs <= 1e-2 or maxabs / scale <= 1e-2, (name, maxabs, scale)


class _ScatterMask(torch.nn.Module):
    """zeros_like(scores).scatter_(1, topk_idx[:, None], 1.0) 的分组路由掩码。"""

    def forward(self, scores):
        idx = torch.topk(scores, 1, dim=1).indices
        return torch.zeros_like(scores).scatter_(1, idx, 1.0)


def test_scatter_mask_npu():
    torch.manual_seed(0)
    scores = torch.randn(2, 4)
    mod = _ScatterMask().eval()
    with torch.no_grad():
        ref = mod(scores)
    out = _run_all_npu(mod, (scores,))
    assert torch.allclose(out.float(), ref.float(), atol=2e-3)


class _ScatterMaskNegInf(torch.nn.Module):
    """x.scatter(1, idx, -inf) + softmax：sparsemixer 的 masked_scores 路径。"""

    def forward(self, x, idx):
        masked = x.scatter(1, idx, float("-inf"))
        return torch.softmax(masked, dim=1)


def test_scatter_neg_inf_softmax_npu():
    torch.manual_seed(0)
    x = torch.randn(2, 4)
    idx = torch.tensor([[1], [3]], dtype=torch.int64)
    mod = _ScatterMaskNegInf().eval()
    with torch.no_grad():
        ref = mod(x, idx)
    out = _run_all_npu(mod, (x, idx))
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref.float(), atol=2e-2)


class _MaxDimKeep(torch.nn.Module):
    def forward(self, x):
        values, indices = torch.max(x, dim=1, keepdim=True)
        return values, indices


class _MaxDimSqueeze(torch.nn.Module):
    def forward(self, x):
        values, indices = torch.max(x, dim=1)
        return values, indices


class _MinDimKeep(torch.nn.Module):
    def forward(self, x):
        values, indices = torch.min(x, dim=1, keepdim=True)
        return values, indices


def test_max_min_dim_both_outputs_npu():
    torch.manual_seed(0)
    x = torch.randn(2, 8)
    for mod in (_MaxDimKeep().eval(), _MaxDimSqueeze().eval(), _MinDimKeep().eval()):
        with torch.no_grad():
            ref = mod(x)
        out = _run_all_npu(mod, (x,))
        assert torch.allclose(out[0].float(), ref[0].float(), atol=2e-2)
        assert torch.equal(out[1].long(), ref[1].long())


class _ConcatAlias(torch.nn.Module):
    def forward(self, a, b):
        return torch.concat([a, b], dim=-1)


def test_concat_alias_npu():
    torch.manual_seed(0)
    a = torch.randn(2, 4)
    b = torch.randn(2, 6)
    mod = _ConcatAlias().eval()
    with torch.no_grad():
        ref = mod(a, b)
    out = _run_all_npu(mod, (a, b))
    assert torch.allclose(out.float(), ref.float(), atol=2e-2)


class _LinearWeightCast(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(6, 4) * 0.1)
        self.b = torch.nn.Parameter(torch.randn(6) * 0.1)

    def forward(self, x):
        return F.linear(x, self.w.to(torch.float32), self.b.to(torch.float32))


def test_linear_weight_cast_npu():
    torch.manual_seed(0)
    x = torch.randn(2, 4)
    mod = _LinearWeightCast().eval()
    with torch.no_grad():
        ref = mod(x)
    out = _run_all_npu(mod, (x,))
    assert torch.allclose(out.float(), ref.float(), atol=2e-2)