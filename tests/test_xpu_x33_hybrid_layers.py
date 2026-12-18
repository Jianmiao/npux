"""X33：混合层（linear/full、conv/full）整模型全 NPU 测试。

覆盖：
- bench/x33_hybrid_layers.py 的 5 个用例：0 回退、单段全 NPU、compile_errors 为空、
  cos ≥ 0.9999、maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）；
- int64→float32 Cast 整图下沉（f16 编译时输出归一为 f16）；
- slice_scatter 任意 step（含 end 超 dim_size 的钳位、空选择）仍落为单条 ScatterND。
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
    "qwen3_next_hybrid2",
    "qwen3_5_moe_hybrid2",
    "lfm2_hybrid2",
    "lfm2_moe_hybrid2",
    "qwen3_next_linear_seq16",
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
    path = ROOT / "bench" / "x33_hybrid_layers.py"
    spec = importlib.util.spec_from_file_location("x33_hybrid_layers", path)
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
def test_x33_hybrid_case_all_npu(name: str):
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


class _IntToFloat(torch.nn.Module):
    def forward(self, x):
        return x.to(torch.float32) * 0.5 + 1.0


def test_int64_to_float32_cast_all_npu():
    torch.manual_seed(0)
    x = torch.randint(0, 128, (1, 1, 8), dtype=torch.int64)
    mod = _IntToFloat().eval()
    with torch.no_grad():
        ref = mod(x)
    out, ir_ops = _run_all_npu(mod, (x,))
    assert out.shape == ref.shape
    assert "Cast" in ir_ops, ir_ops
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


class _StepSliceScatter(torch.nn.Module):
    def forward(self, x, v):
        return torch.slice_scatter(x, v, dim=2, start=1, end=10, step=3)


def test_slice_scatter_step3_multi_positions():
    torch.manual_seed(0)
    x = torch.randn(1, 8, 8)
    v = torch.randn(1, 8, 3)
    mod = _StepSliceScatter().eval()
    with torch.no_grad():
        ref = mod(x, v)
    out, ir_ops = _run_all_npu(mod, (x, v))
    assert out.shape == ref.shape
    assert ir_ops.count("ScatterND") == 1, ir_ops
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


class _StepSliceScatterClampedEmpty(torch.nn.Module):
    def forward(self, x, v):
        z = torch.slice_scatter(x, v, dim=2, start=1, end=33, step=3)
        return torch.slice_scatter(z, z[..., :0], dim=2, start=2, end=30, step=3)


def test_slice_scatter_step_clamped_and_empty():
    torch.manual_seed(0)
    x = torch.randn(1, 8, 2)
    v = torch.randn(1, 8, 1)
    mod = _StepSliceScatterClampedEmpty().eval()
    with torch.no_grad():
        ref = mod(x, v)
    out, ir_ops = _run_all_npu(mod, (x, v))
    assert out.shape == ref.shape
    assert ir_ops.count("ScatterND") == 1, ir_ops
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3