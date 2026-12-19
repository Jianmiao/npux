"""X40：编码器 / 遗留架构（Reformer / RoFormer / DeBERTa-v2 / MPNet /
RoBERTa-PreLayerNorm / ELECTRA）测试。"""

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
    "reformer",
    "roformer",
    "deberta_v2",
    "mpnet",
    "roberta_prelayernorm",
    "electra",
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
    path = ROOT / "bench" / "x40_encoder_arch_sweep.py"
    spec = importlib.util.spec_from_file_location("x40_encoder_arch_sweep", path)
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
def test_x40_encoder_arch_case_all_npu(name: str):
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


def test_reshape_as_alias_registered():
    from npux.frontend.aten_lowering import supported_keys

    keys = set(supported_keys())
    assert "reshape_as.default" in keys
    assert "reshape_as" in keys


def test_gather_int_data_roundtrip_via_float():
    """整数 data 的 GatherElements 经浮点中转后数值正确（vpux 直接跑 i32 会产错值）。"""
    backend = _require_npu()

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "buf", torch.arange(66, dtype=torch.int32).reshape(1, 66),
                persistent=False,
            )

        def forward(self, x):
            idx = (x * torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=x.dtype)).long().reshape(1, 8)
            return torch.gather(self.buf, 1, idx)

    m = M().eval()
    x = torch.ones(1, 8, dtype=torch.float32)
    with torch.no_grad():
        ref = m(x)
    runner = TorchExportRunner.from_module(
        m, (x,), backend=backend, dtype="float16", fallback_device="cpu",
        compile_cache=False,
    )
    try:
        runner.compile()
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, {
            k: v.splitlines()[0] for k, v in runner.compile_errors.items()
        }
        out = runner.run(x)
    finally:
        runner.close()
    assert torch.equal(out.to(torch.int32), ref.to(torch.int32)), (out, ref)