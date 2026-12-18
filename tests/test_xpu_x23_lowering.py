"""X23 lowering 与数值健壮性单元测试。

覆盖本轮新增/修复的前端能力：
- ``aten.repeat`` 的 rank 扩展语义（GPT-J ``embed_positions.repeat(1,1,1)``）；
- ``aten.pow.Scalar``（MPT 的 ``pow.Scalar`` 标量指数）；
- ``where.ScalarOther`` / ``where.ScalarSelf`` 的 f16 安全标量钳位 + ``to(bool)``
  数值掩码语义（MPT 的 finfo.min 注意力掩码链路）；
- 导出图死代码清理（无消费者的 bool 分支不再把整图切成 fallback 段）；
- ``rmsnorm_scale`` 幂次缩放重写：小激活（OLMo2）补精度，大激活（Gemma2）不溢出；
- bf16 模型守卫由既有 ``test_xpu_x3_weights.py`` 继续覆盖。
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


def _compile_run(module, args, backend):
    torch.manual_seed(0)
    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(
        module, args, backend=backend, dtype="float16", fallback_device="cpu",
        compile_cache=False,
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
        plan_seg = runner.plan.segments[0]
        return ref, out, plan_seg
    finally:
        runner.close()


def test_repeat_rank_expansion_all_npu():
    """``(2,3).repeat(1,1,1)`` → (1,2,3)：左侧补维后 Tile。"""
    backend = _require_npu()

    class Rep(torch.nn.Module):
        def forward(self, x):
            return x.repeat(1, 1, 1)

    args = (torch.randn(2, 3),)
    ref, out, seg = _compile_run(Rep().eval(), args, backend)
    assert tuple(out.shape) == tuple(ref.shape) == (1, 2, 3)
    assert "Tile" in seg.ir_ops
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


def test_pow_scalar_lowering_all_npu():
    """``torch.pow(x, 2.0)`` / ``x.pow(3.0)`` 走 ``pow.Scalar``，0 回退。"""
    backend = _require_npu()

    class PowS(torch.nn.Module):
        def forward(self, x):
            return torch.pow(x, 2.0) + x.pow(3.0)

    args = (torch.linspace(-0.8, 0.8, 12).reshape(3, 4),)
    ref, out, seg = _compile_run(PowS().eval(), args, backend)
    assert "Pow" in seg.ir_ops
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


@pytest.mark.parametrize("scalar_pos", ["other", "self"])
def test_where_scalar_f16_clamp_and_to_bool(scalar_pos: str):
    """f16 安全标量钳位 + ``to(bool)`` 非零数值化（MPT 掩码链）：0 回退且无 NaN/Inf。"""
    backend = _require_npu()

    class MaskChain(torch.nn.Module):
        def forward(self, x):
            z = x * 0.0
            neg = torch.finfo(torch.float32).min
            cond = x > 0
            if scalar_pos == "other":
                y = torch.where(cond, z, neg)
            else:
                y = torch.where(cond, neg, z)
            return y.to(torch.bool).float() * x + 1.0

    args = (torch.tensor([[0.5, -0.25, 1.0], [-1.5, 0.0, 2.0]]),)
    ref, out, seg = _compile_run(MaskChain().eval(), args, backend)
    assert "Clip" in seg.ir_ops  # to(bool) 非零→1、零→0 的数值掩码路径
    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


def test_dead_branch_dce_all_npu():
    """导出图里无消费者的 bool 死分支被清掉，不产生 fallback 段。"""
    backend = _require_npu()

    class Dead(torch.nn.Module):
        def forward(self, x):
            dead = x > 0
            dead2 = dead.expand_as(x)
            return x * 2.0

    args = (torch.randn(3, 4),)
    ref, out, seg = _compile_run(Dead().eval(), args, backend)
    assert seg.kind == "npu"
    assert "gt" not in seg.node_names and "expand_as" not in seg.node_names, seg.node_names
    assert seg.node_names == ["mul"], seg.node_names
    assert _cos(out, ref) >= 0.9999


def test_rmsnorm_scale_tiny_input_precision():
    """小激活 OLMo2RMSNorm：平方项被抬出 f16 次正规区，误差从 1e-1 降到 1e-3 内。"""
    backend = _require_npu()
    from transformers.models.olmo2.modeling_olmo2 import Olmo2RMSNorm

    torch.manual_seed(0)
    norm = Olmo2RMSNorm(64, eps=1e-5).eval()
    with torch.no_grad():
        norm.weight.normal_(0.0, 0.05)
    args = (torch.randn(1, 8, 64) * 3e-3,)
    ref, out, seg = _compile_run(norm, args, backend)
    graph = seg.graph
    assert any(op.name.startswith("rms_scale") for op in graph.ops), [op.name for op in graph.ops]
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


def test_rmsnorm_scale_large_input_no_overflow():
    """大激活 Gemma2RMSNorm（k=8，平方溢出阈值 |x|<32）：不得出现整行归零。"""
    backend = _require_npu()
    from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm

    torch.manual_seed(0)
    norm = Gemma2RMSNorm(64, eps=1e-6).eval()
    with torch.no_grad():
        norm.weight.normal_(0.0, 0.05)
    x = torch.randn(1, 8, 64) * 1.5
    # 刻意构造一个 5.4 的离群值（上一版 k=64 在此处平方溢出）
    x[0, 3, 21] = 5.4
    args = (x,)
    ref, out, seg = _compile_run(norm, args, backend)
    graph = seg.graph
    assert any(op.name.startswith("rms_scale") for op in graph.ops)
    assert torch.isfinite(out).all()
    row_norms = out[0].float().norm(dim=-1)
    assert float(row_norms.min()) > 0.05, row_norms.tolist()
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 1e-2