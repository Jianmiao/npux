"""X29：MoE 稀疏路由层（batched_mm）全 NPU + TopK indices / masked_fill_ / Clamp 微图测试。"""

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
    "qwen2_moe_sparse", "qwen3_moe_sparse", "mixtral_sparse", "olmoe_sparse",
    "flex_olmo_sparse", "afmoe_sparse", "gptoss_sparse", "lfm2_moe_sparse",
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
    path = ROOT / "bench" / "x29_decoder_sweep.py"
    spec = importlib.util.spec_from_file_location("x29_decoder_sweep", path)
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
def test_x29_moe_sparse_case_all_npu(name: str):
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


class _TopKBoth(torch.nn.Module):
    def forward(self, x):
        values, indices = torch.topk(x, 2, dim=-1)
        return values, indices


class _TopKIndices(torch.nn.Module):
    def forward(self, x):
        return torch.topk(x, 2, dim=-1).indices


def test_topk_indices_npu():
    torch.manual_seed(0)
    x = torch.randn(2, 8)
    for mod in (_TopKBoth().eval(), _TopKIndices().eval()):
        with torch.no_grad():
            ref = mod(x)
        out = _run_all_npu(mod, (x,))
        if isinstance(ref, tuple):
            assert torch.equal(out[1], ref[1])
            assert torch.allclose(out[0].float(), ref[0].float(), atol=1e-2)
        else:
            assert torch.equal(out, ref)


class _MaskedFillMaskChain(torch.nn.Module):
    def forward(self, logits, x):
        idx = torch.argmax(logits, dim=-1)
        mask = idx >= 2
        return x.masked_fill_(mask.unsqueeze(-1), 0.0)


def test_masked_fill_inplace_mask_chain_npu():
    torch.manual_seed(0)
    logits = torch.randn(2, 8)
    x = torch.randn(2, 8)
    mod = _MaskedFillMaskChain().eval()
    with torch.no_grad():
        ref = mod(logits, x)
    out = _run_all_npu(mod, (logits, x))
    assert torch.allclose(out.float(), ref.float(), atol=2e-2)


class _ClampMaxOnly(torch.nn.Module):
    def forward(self, x):
        return torch.clamp(x, max=7.0)


def test_clamp_max_only_npu():
    torch.manual_seed(0)
    x = torch.randn(2, 8) * 5.0
    mod = _ClampMaxOnly().eval()
    with torch.no_grad():
        ref = mod(x)
    out = _run_all_npu(mod, (x,))
    assert torch.allclose(out.float(), ref.float(), atol=2e-2)