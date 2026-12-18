"""X22-2：decoder 架构第二轮（Gemma / GPT-NeoX / Phi / Cohere / StableLM / Falcon）。

分工：
- 整网级用例复用 ``bench/x22_decoder_sweep.py`` 的构造器：断言 0 回退、单段全 NPU、
  compile_errors 为空、cos/maxabs 达标；
- ``test_numpy_t_lowering_all_npu`` 守住新增的 ``aten.numpy_T``（按维逆序 Transpose）；
- ``test_force_no_vmap_masks_restores_table`` 守住导出期禁用 vmap 的全局状态还原：
  Falcon 的 causal mask 构造会触发 ``torch.vmap``，导出图留下 functorch 节点；
  ``_force_no_vmap_masks`` 只在导出那一次调用期间改内存字典，结束后必须逐项还原。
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
    """直接复用 bench/x22_decoder_sweep.py 的用例构造器，避免两边定义漂移。"""
    import importlib.util

    path = ROOT / "bench" / "x22_decoder_sweep.py"
    spec = importlib.util.spec_from_file_location("x22_decoder_sweep", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.build_cases())[name]()


DECODER_CASES = [
    "gemma_l1", "gpt_neox_l1", "phi_l1", "cohere_l1", "stablelm_l1", "falcon_l1",
]


@pytest.mark.parametrize("name", DECODER_CASES)
def test_x22_decoder_case_all_npu(name: str):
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


def test_numpy_t_lowering_all_npu():
    """X22：``x.T``（aten.numpy_T）→ 按维逆序的 Transpose，整网 0 回退。"""
    backend = _require_npu()

    class T2(torch.nn.Module):
        def forward(self, x):
            return x.T @ x

    class T3(torch.nn.Module):
        def forward(self, x):
            return x.T.contiguous()

    torch.manual_seed(0)
    cases = [
        ("t2d_matmul", T2().eval(), (torch.randn(4, 6),)),
        ("t3d", T3().eval(), (torch.randn(2, 3, 4),)),
    ]
    for tag, module, args in cases:
        with torch.no_grad():
            ref = module(*args)
        runner = TorchExportRunner.from_module(
            module, args, backend=backend, dtype="float16", fallback_device="cpu"
        )
        try:
            runner.compile()
            assert not runner.plan.fallback_nodes, (tag, runner.plan.fallback_nodes)
            assert not runner.compile_errors, (tag, runner.compile_errors)
            assert len(runner.plan.segments) == 1, (tag, [s.kind for s in runner.plan.segments])
            out = runner.run(*args)
        finally:
            runner.close()
        assert out.shape == ref.shape, tag
        assert _cos(out, ref) >= 0.9999, tag
        maxabs = float((out.float() - ref.float()).abs().max())
        scale = max(float(ref.abs().max()), 1e-6)
        assert maxabs <= 1e-2 or maxabs / scale <= 1e-2, (tag, maxabs, scale)


def test_force_no_vmap_masks_restores_table():
    """导出期强制 use_vmap=False 只作用于那次 export，结束后原函数逐项还原。"""
    from transformers import masking_utils as mu

    backend = _require_npu()
    torch.manual_seed(0)
    module, args = _build_case("falcon_l1")
    before = dict(mu.ALL_MASK_ATTENTION_FUNCTIONS.items())
    runner = TorchExportRunner.from_module(
        module, args, backend=backend, dtype="float16", fallback_device="cpu"
    )
    runner.close()
    after = dict(mu.ALL_MASK_ATTENTION_FUNCTIONS.items())
    assert set(after) == set(before)
    for k, fn in before.items():
        assert after[k] is fn, k