"""X39：杂项剩余架构（FNet / Chameleon / Gemma3n-Text）测试。"""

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

CASES = ["fnet", "chameleon", "gemma3n_text"]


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
    path = ROOT / "bench" / "x39_misc_arch_sweep.py"
    spec = importlib.util.spec_from_file_location("x39_misc_arch_sweep", path)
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
def test_x39_misc_arch_case_all_npu(name: str):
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


def test_fnet_fourier_rewrite_removes_fft_and_real():
    from transformers import FNetConfig, FNetModel

    from npux.frontend.fnet_fourier import apply_fnet_fourier_rewrite
    from npux.frontend.torch_export import _force_no_vmap_masks

    cfg = FNetConfig(
        vocab_size=128, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, max_position_embeddings=8, type_vocab_size=2,
        hidden_dropout_prob=0.0, use_tpu_fourier_optimizations=False,
    )
    model = FNetModel(cfg).eval()

    class W(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids):
            return self.m(input_ids=ids).last_hidden_state

    w = W(model).eval()
    args = (torch.randint(0, 128, (1, 8)),)
    with torch.no_grad(), _force_no_vmap_masks():
        ep = torch.export.export(w, args, strict=False)
    assert apply_fnet_fourier_rewrite(ep) == 1
    targets = [str(getattr(n, "target", "")) for n in ep.graph.nodes]
    assert not any("fft_fftn" in t for t in targets)
    assert not any(t in ("aten.real.default", "aten.real") for t in targets)
    # 幂等：再次调用不再改写。
    assert apply_fnet_fourier_rewrite(ep) == 0


def test_multiply_tensor_alias_registered():
    from npux.frontend.aten_lowering import supported_keys

    keys = set(supported_keys())
    assert "multiply.Tensor" in keys
    assert "multiply.default" in keys