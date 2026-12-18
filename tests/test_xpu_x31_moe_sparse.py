"""X31：第三轮稀疏 MoE / MLA-DSA 全 NPU + 多索引 scatter / -inf 常量微图测试。"""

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
    "deepseek_v3_sparse", "dots1_sparse", "glm4_moe_lite_sparse",
    "hunyuan_v1_moe_sparse", "minimax_m2_sparse",
    "qwen3_next_sparse", "qwen3_5_moe_sparse", "glm_moe_dsa_sparse",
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
    path = ROOT / "bench" / "x31_decoder_sweep.py"
    spec = importlib.util.spec_from_file_location("x31_decoder_sweep", path)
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
def test_x31_moe_sparse_case_all_npu(name: str):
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


class _ScatterMultiIndex(torch.nn.Module):
    """多索引 scatter：index 在 scatter 维长度为 K>1（重复索引 + 未覆盖列）。"""

    def forward(self, base, idx):
        return base.scatter(1, idx, 1.0)


def test_scatter_multi_index_union_npu():
    torch.manual_seed(0)
    base = torch.randn(2, 6)
    # 第二行有重复索引 5，第一行留下列 1/3/4 不动
    idx = torch.tensor([[0, 2, 4], [1, 5, 5]], dtype=torch.int64)
    mod = _ScatterMultiIndex().eval()
    with torch.no_grad():
        ref = mod(base, idx)
    out = _run_all_npu(mod, (base, idx))
    assert torch.allclose(out.float(), ref.float(), atol=2e-3)


class _FullNegInfScatter(torch.nn.Module):
    """GLM-MoE-DSA 的 index_mask：full(-inf).scatter_(-1, topk, 0.0) 再加分数。"""

    def forward(self, scores, idx):
        mask = torch.full(scores.shape, float("-inf")).scatter_(-1, idx, 0.0)
        return scores + mask


def test_full_neg_inf_multi_scatter_npu():
    torch.manual_seed(0)
    scores = torch.randn(1, 4, 6)
    idx = torch.tensor([[[0, 2, 5], [1, 3, 4], [0, 1, 2], [3, 4, 5]]], dtype=torch.int64)
    mod = _FullNegInfScatter().eval()
    with torch.no_grad():
        ref = mod(scores, idx)
    out = _run_all_npu(mod, (scores, idx))
    assert torch.isfinite(out).all()
    finite = torch.isfinite(ref)
    # 未选中位置 NPU 侧用 f16 安全哨兵 -30000 表示 -inf（softmax 意义等价）
    assert torch.allclose(out.float()[finite], ref[finite].float(), atol=2e-2)
    assert (out.float()[~finite] <= -1e3).all()