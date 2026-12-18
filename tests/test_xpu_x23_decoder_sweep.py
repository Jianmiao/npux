"""X23：decoder 架构第三轮（Falcon 三变体 / GPTBigCode / Persimmon / OLMo / OLMo2 / BLOOM / GPT-J / MPT / Gemma2）。

整网级用例直接复用 ``bench/x23_decoder_sweep.py`` 的构造器，断言 0 回退、单段全 NPU、
compile_errors 为空、cos/maxabs 达标。
"""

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


def _build_case(name: str):
    import importlib.util

    path = ROOT / "bench" / "x23_decoder_sweep.py"
    spec = importlib.util.spec_from_file_location("x23_decoder_sweep", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.build_cases())[name]()


DECODER_CASES = [
    "falcon_mqa", "falcon_nd", "falcon_alibi",
    "gpt_bigcode_l1", "persimmon_l1", "olmo_l1", "olmo2_l1",
    "bloom_l1", "gptj_l1", "mpt_l1", "gemma2_l1",
]


@pytest.mark.parametrize("name", DECODER_CASES)
def test_x23_decoder_case_all_npu(name: str):
    backend = _require_npu()
    torch.manual_seed(0)
    module, args = _build_case(name)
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
    assert out.shape == ref.shape, (out.shape, ref.shape)
    cos = _cos(out, ref)
    maxabs = float((out.float() - ref.float()).abs().max())
    scale = max(float(ref.abs().max()), 1e-6)
    assert cos >= 0.9999, cos
    assert maxabs <= 1e-2 or maxabs / scale <= 1e-2, (maxabs, scale)