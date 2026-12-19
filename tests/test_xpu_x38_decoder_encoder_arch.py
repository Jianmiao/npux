"""X38：剩余 Decoder / Encoder 架构扫描（16 架构）测试。

覆盖：
- bench/x38_decoder_encoder_sweep.py 全部 16 个架构：0 回退、单段全 NPU、
  compile_errors 为空、cos ≥ 0.9999、maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）；
- `_MASK_USERS` 含 slice / expand_as / sum.dim_IntList（GPT-Neo / XLM 掩码链）；
- where 的大负常量（torch.finfo.min）在 f16 下不溢出成 inf，且有效位置不被
  `(a-c)*m` 的抵消吃掉（GPT-Neo 修复的回归探针）。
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
    "codegen",
    "xlnet",
    "modernbert",
    "modernbert_decoder",
    "bitnet",
    "helium",
    "nanochat",
    "eurobert",
    "glm",
    "diffllama",
    "nomic_bert",
    "ernie",
    "megatron_bert",
    "albert",
    "gpt_neo",
    "xlm",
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
    path = ROOT / "bench" / "x38_decoder_encoder_sweep.py"
    spec = importlib.util.spec_from_file_location("x38_decoder_encoder_sweep", path)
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
def test_x38_decoder_encoder_case_all_npu(name: str):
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


def test_mask_users_includes_x38_ops():
    from npux.frontend import torch_export as te

    for key in ("aten.slice.Tensor", "aten.slice", "aten.expand_as.default",
                "aten.sum.dim_IntList"):
        assert key in te._MASK_USERS, key


class _WhereHugeNeg(torch.nn.Module):
    def forward(self, x):
        mask = torch.arange(x.shape[-1]).view(1, 1, 1, -1) >= x.shape[-1] // 2
        return torch.where(mask, x, torch.finfo(torch.float32).min)


def test_where_huge_negative_constant_all_npu():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 8, 8) * 0.1
    mod = _WhereHugeNeg().eval()
    out, _ir_ops = _run_all_npu(mod, (x,))
    out = out.float()
    assert torch.isfinite(out).all(), out
    # 右半（mask=True）必须原样保留注意力分数，不能被 -30000 的抵消吃掉。
    assert float((out[..., 4:] - x[..., 4:]).abs().max()) <= 2e-3
    # 左半（mask=False）应为安全大负值。
    assert float(out[..., :4].max()) <= -20000.0