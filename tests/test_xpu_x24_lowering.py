"""X24 lowering 单元测试：``expm1`` 下沉（Apertus 激活/门控链用到）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.torch_export import TorchExportRunner  # noqa: E402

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
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a @ b) / (denom + 1e-12))


def test_expm1_lowering_all_npu():
    """``torch.expm1`` 降为 ``Exp - 1``：0 回退、单段全 NPU、数值达标。"""
    backend = _require_npu()

    class E(torch.nn.Module):
        def forward(self, x):
            return torch.expm1(x)

    args = (torch.linspace(-2.0, 2.0, 16).reshape(4, 4),)
    torch.manual_seed(0)
    with torch.no_grad():
        ref = E().eval()(*args)
    runner = TorchExportRunner.from_module(
        E().eval(), args, backend=backend, dtype="float16", fallback_device="cpu",
        compile_cache=False,
    )
    try:
        runner.compile()
        assert not runner.degraded
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, {
            k: v.splitlines()[0] for k, v in runner.compile_errors.items()
        }
        assert len(runner.plan.segments) == 1
        seg = runner.plan.segments[0]
        assert "Exp" in seg.ir_ops and "Sub" in seg.ir_ops, seg.ir_ops
        out = runner.run(*args)
    finally:
        runner.close()
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3