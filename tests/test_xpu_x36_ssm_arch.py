"""X36：SSM / 混合架构第二轮 + movedim lowering 测试。

覆盖：
- bench/x36_ssm_arch_sweep.py 的 9 个用例：Bamba x3、FalconH1、NemotronH x2、
  OlmoHybrid、Mamba(seq8)、FalconMamba(seq8)：0 回退、单段全 NPU、
  compile_errors 为空、cos ≥ 0.9999、maxabs ≤ 1e-2（或相对峰值 ≤ 1e-2）；
- movedim.int（单维、负维）与 movedim.intlist（多维多目标）整图 NPU 数值对拍，
  并断言 IR 里折叠成 Transpose；
- movedim 两个 overload 已注册。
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
    "bamba_attn_mamba",
    "bamba_mamba_attn",
    "bamba_mamba_only",
    "falcon_h1",
    "nemotron_mamba_attn",
    "nemotron_mamba_only",
    "olmo_hybrid_linear_full",
    "mamba_seq8",
    "falcon_mamba_seq8",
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
    path = ROOT / "bench" / "x36_ssm_arch_sweep.py"
    spec = importlib.util.spec_from_file_location("x36_ssm_arch_sweep", path)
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
def test_x36_ssm_case_all_npu(name: str):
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


class _MovedimSingle(torch.nn.Module):
    def forward(self, x):
        return torch.movedim(x, 2, 0)


class _MovedimNegative(torch.nn.Module):
    def forward(self, x):
        return torch.movedim(x, -1, 1)


class _MovedimList(torch.nn.Module):
    def forward(self, x):
        return torch.movedim(x, (0, 2), (3, 1))


@pytest.mark.parametrize("cls,shape", [
    (_MovedimSingle, (1, 8, 4, 5)),
    (_MovedimNegative, (2, 3, 4, 5)),
    (_MovedimList, (2, 3, 4, 5)),
])
def test_movedim_all_npu(cls, shape):
    torch.manual_seed(0)
    x = torch.randn(*shape)
    mod = cls().eval()
    with torch.no_grad():
        ref = mod(x)
    out, ir_ops = _run_all_npu(mod, (x,))
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert "Transpose" in ir_ops, ir_ops
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


def test_movedim_registry_keys():
    from npux.frontend import aten_lowering as al

    assert "movedim.int" in al._REGISTRY
    assert "movedim.intlist" in al._REGISTRY