"""X37：状态空间 / 线性循环架构第三轮测试。

覆盖：
- bench/x37_state_space_arch_sweep.py 的 5 个用例：Mamba2(2 层)、RWKV(2 层)、
  Zamba v1(3 层)、RecurrentGemma(2 层 recurrent / 3 层含 attention)：
  0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999、
  maxabs ≤ 1e-2（或相对峰值 ≤ 1e-2）；
- RWKV 未预热 fresh 模型直接导出：`_fold_identity_inplace_param_ops` 折叠
  `param.div_(1)`，单段全 NPU；
- `_MASK_USERS` 含 `aten.mul.Tensor`（RecurrentGemma 的 `~reset * multiplier`）；
- constant Pad 负 padding（裁剪 / 裁剪+补零 / 纯正 padding）单段全 NPU 数值对拍，
  并检查 lowering 形态（裁剪走 Slice，正 padding 走 Pad）。
"""

from __future__ import annotations

import copy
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
    "mamba2_2layer",
    "rwkv_seq8",
    "zamba_v1_3layer",
    "recurrent_gemma_recurrent",
    "recurrent_gemma_attn",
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
    path = ROOT / "bench" / "x37_state_space_arch_sweep.py"
    spec = importlib.util.spec_from_file_location("x37_state_space_arch_sweep", path)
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
def test_x37_state_space_case_all_npu(name: str):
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


def test_rwkv_fresh_export_without_warmup():
    """RWKV 首次 eval 前向的 div_(1) 不能把 linear 权重顶出 lifted parameter。"""
    torch.manual_seed(0)
    module, args = _build_case("rwkv_seq8")
    fresh = copy.deepcopy(module)
    assert getattr(fresh.m, "layers_are_rescaled", None) is False
    with torch.no_grad():
        ref = module(*args)
    out, _ir_ops = _run_all_npu(fresh, args)
    cos = _cos(out, ref)
    maxabs = float((out.float() - ref.float()).abs().max())
    assert cos >= 0.9999, cos
    assert maxabs <= 1e-2, maxabs


def test_mask_users_includes_mul_tensor():
    from npux.frontend import torch_export as te

    assert "aten.mul.Tensor" in te._MASK_USERS
    assert "aten.add.Tensor" in te._MASK_USERS


class _PadModule(torch.nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = torch.nn.ZeroPad2d(pad)

    def forward(self, x):
        return self.pad(x)


@pytest.mark.parametrize("pad,expect_slice,expect_pad", [
    ((0, 0, 1, -1), True, True),    # RWKV time_shift：底部裁 1 + 顶部补 1
    ((0, 0, 0, -2), True, False),   # 纯裁剪
    ((2, 3, 1, 2), False, True),    # 纯正 padding（回归）
])
def test_constant_pad_negative_all_npu(pad, expect_slice, expect_pad):
    torch.manual_seed(0)
    x = torch.randn(1, 8, 16)
    mod = _PadModule(pad).eval()
    with torch.no_grad():
        ref = mod(x)
    out, ir_ops = _run_all_npu(mod, (x,))
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3
    assert ("Slice" in ir_ops) == expect_slice, ir_ops
    assert ("Pad" in ir_ops) == expect_pad, ir_ops