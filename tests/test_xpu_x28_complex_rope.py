"""X28：复数 RoPE 实数化改写 + DeepSeek-V2 MLA dense 层整网测试。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.complex_rope import apply_complex_rope_rewrite  # noqa: E402
from npux.frontend.torch_export import (  # noqa: E402
    TorchExportRunner,
    _inline_grad_enabled_hops,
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
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a @ b) / (denom + 1e-12))


class _ComplexRoPEMicro(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", torch.tensor([0.1, 0.2, 0.3, 0.4]))

    def forward(self, x):
        seq = x.shape[-2]
        pos = torch.arange(seq, dtype=torch.float32)
        freqs = pos[:, None] * self.inv_freq[None, :]
        cis = torch.polar(torch.ones_like(freqs), freqs).unsqueeze(0).unsqueeze(0)
        xc = torch.view_as_complex(x.float().reshape(1, 2, seq, -1, 2))
        return torch.view_as_real(xc * cis).flatten(3)


def test_complex_rope_rewrite_removes_complex_nodes():
    torch.manual_seed(0)
    mod = _ComplexRoPEMicro().eval()
    args = (torch.randn(1, 2, 8, 8),)
    ep = torch.export.export(mod, args, strict=False)
    _inline_grad_enabled_hops(ep)
    changed = apply_complex_rope_rewrite(ep)
    assert changed > 0
    leftover = []
    for n in ep.graph.nodes:
        v = n.meta.get("val")
        if isinstance(v, torch.Tensor) and v.is_complex():
            leftover.append(n.name)
    assert not leftover, leftover


def test_complex_rope_micro_npu():
    backend = _require_npu()
    torch.manual_seed(0)
    mod = _ComplexRoPEMicro().eval()
    args = (torch.randn(1, 2, 8, 8),)
    with torch.no_grad():
        ref = mod(*args)
    runner = TorchExportRunner.from_module(
        mod, args, backend=backend, dtype="float16", fallback_device="cpu",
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
        out = runner.run(*args)
    finally:
        runner.close()
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


def test_deepseek_v2_dense_all_npu():
    backend = _require_npu()
    path = ROOT / "bench" / "x28_decoder_sweep.py"
    spec = importlib.util.spec_from_file_location("x28_decoder_sweep", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(0)
    module, args = dict(mod.build_cases())["deepseek_v2_dense"]()
    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(
        module, args, backend=backend, dtype="float16", fallback_device="cpu"
    )
    try:
        runner.compile()
        assert not runner.degraded
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, {
            k: v.splitlines()[0] for k, v in runner.compile_errors.items()
        }
        assert len(runner.plan.segments) == 1, [s.kind for s in runner.plan.segments]
        out = runner.run(*args)
    finally:
        runner.close()
    assert out.shape == ref.shape
    cos = _cos(out, ref)
    maxabs = float((out.float() - ref.float()).abs().max())
    scale = max(float(ref.abs().max()), 1e-6)
    assert cos >= 0.9999, cos
    assert maxabs <= 1e-2 or maxabs / scale <= 1e-2, (maxabs, scale)