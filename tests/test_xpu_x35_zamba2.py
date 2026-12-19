"""X35：Zamba2 混合架构全 NPU + cumsum 任意维 / concatenate 别名测试。

覆盖：
- bench/x35_zamba2_cumsum.py 的 2 个 Zamba2 用例：0 回退、单段全 NPU、
  compile_errors 为空、cos ≥ 0.9999、maxabs ≤ 1e-2（或相对峰值 ≤ 1e-2）；
- cumsum 在 rank-4 张量 dim=0/1/2/3 上的整图 NPU 数值对拍；
- torch.concatenate（aten.concatenate.default）走 cat lowering。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.torch_export import TorchExportRunner  # noqa: E402

torch.set_num_threads(1)

CASES = [
    "zamba2_mamba_hybrid",
    "zamba2_hybrid2",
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
    path = ROOT / "bench" / "x35_zamba2_cumsum.py"
    spec = importlib.util.spec_from_file_location("x35_zamba2_cumsum", path)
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
        out = runner.run(*args)
        seg = runner.plan.segments[0]
        return out, list(seg.ir_ops)
    finally:
        runner.close()


@pytest.mark.parametrize("name", CASES)
def test_x35_zamba2_case_all_npu(name: str):
    torch.manual_seed(0)
    module, args = _build_case(name)
    with torch.no_grad():
        ref = module(*args)
    out, _ir_ops = _run_all_npu(module, args)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    cos = _cos(out, ref)
    maxabs = float((out.float() - ref.float()).abs().max())
    scale = max(float(ref.abs().max()), 1e-6)
    assert cos >= 0.9999, (name, cos)
    assert maxabs <= 1e-2 or maxabs / scale <= 1e-2, (name, maxabs, scale)


class _CumsumDim(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.cumsum(x, dim=self.dim)


@pytest.mark.parametrize("dim", [0, 1, 2, 3])
def test_cumsum_any_dim_all_npu(dim: int):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4, 5)
    mod = _CumsumDim(dim).eval()
    with torch.no_grad():
        ref = mod(x)
    out, ir_ops = _run_all_npu(mod, (x,))
    assert out.shape == ref.shape
    assert "MatMul" in ir_ops, ir_ops
    assert float((out.float() - ref.float()).abs().max()) <= 6e-3


class _ConcatenateAlias(torch.nn.Module):
    def forward(self, x, y):
        return torch.concatenate([x, y], dim=2)


def test_concatenate_alias_all_npu():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 3)
    y = torch.randn(1, 2, 4)
    mod = _ConcatenateAlias().eval()
    with torch.no_grad():
        ref = mod(x, y)
    out, ir_ops = _run_all_npu(mod, (x, y))
    assert out.shape == ref.shape == (1, 2, 7)
    assert "Concat" in ir_ops, ir_ops
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3