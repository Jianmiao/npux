"""X25 IR pass 单元测试：Expand 广播简化 + 静态 trig 表折叠。"""

from __future__ import annotations

import sys
from pathlib import Path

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
        import pytest

        pytest.skip("NPU 不可用")
    return backend


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a @ b) / (denom + 1e-12))


def _run(module, args, backend):
    torch.manual_seed(0)
    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(
        module, args, backend=backend, dtype="float16", fallback_device="cpu",
        compile_cache=False,
    )
    try:
        runner.compile()
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, {
            k: v.splitlines()[0] for k, v in runner.compile_errors.items()
        }
        assert len(runner.plan.segments) == 1
        out = runner.run(*args)
        return ref, out, runner.plan.segments[0].graph
    finally:
        runner.close()


def test_expand_broadcast_simplify_1d_weight():
    """(1,2,8,16) * (16,) 显式 Expand+Mul 被简化为直接广播 Mul。"""
    backend = _require_npu()

    class W(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(16) * 0.05)

        def forward(self, x):
            return x * self.w

    x = torch.randn(1, 2, 8, 16) * 0.05
    ref, out, graph = _run(W().eval(), (x,), backend)
    assert not any(op.type == "Expand" for op in graph.ops), [op.type for op in graph.ops]
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


def test_expand_broadcast_simplify_activation():
    """(1,2,8,64) + (1,1,8,64) 的显式 Expand+Add 被简化为直接广播 Add。"""
    backend = _require_npu()

    class A(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    x = torch.randn(1, 2, 8, 64) * 0.05
    y = torch.randn(1, 1, 8, 64) * 0.05
    ref, out, graph = _run(A().eval(), (x, y), backend)
    assert not any(op.type == "Expand" for op in graph.ops), [op.type for op in graph.ops]
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 3e-3


def test_trig_table_folding_static():
    """静态 inv_freq×arange → cos/sin 整条多项式子图折成常量权重。"""
    backend = _require_npu()

    class T(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("inv_freq", torch.randn(4) * 0.1)

        def forward(self):
            pos = torch.arange(8, dtype=torch.float32)
            freqs = pos[:, None] * self.inv_freq[None, :]
            return torch.cos(freqs), torch.sin(freqs)

    torch.manual_seed(0)
    mod = T().eval()
    with torch.no_grad():
        ref = mod()
    # 无输入：export 需要占位输入；用带 dummy 输入的模块
    class T2(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, dummy):
            a, b = self.m()
            return a + b * 0.0 + dummy * 0.0

    args = (torch.zeros(1, 8, 4),)
    ref2, out, graph = _run(T2(mod).eval(), args, backend)
    trig_subops = [op.name for op in graph.ops if op.name.startswith("cos__") or op.name.startswith("sin__")]
    assert not trig_subops, trig_subops[:5]
    assert "cos" in graph.weights and "sin" in graph.weights, list(graph.weights)
    assert _cos(out, ref2) >= 0.9999
    assert float((out.float() - ref2.float()).abs().max()) <= 2e-3


def test_trig_table_folding_runtime_input_kept():
    """运行时输入 x 的 cos 不折叠，仍走多项式路径且数值达标。"""
    backend = _require_npu()

    class C(torch.nn.Module):
        def forward(self, x):
            return torch.cos(x)

    x = torch.linspace(-2.5, 2.5, 24).reshape(4, 6)
    ref, out, graph = _run(C().eval(), (x,), backend)
    assert any(op.name.startswith("cos__") for op in graph.ops)
    assert "cos" not in graph.weights
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 1e-2