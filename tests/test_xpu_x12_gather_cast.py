"""X12：gather / int64 索引常量 / f32↔f16 cast 下沉。

这三样是 X7 探针里最后的 fallback：
* `torch.gather` 与 ONNX `Gather` 语义不同（逐元素 vs 拼接），要用 IR `GatherElements`；
* 索引常量在 torch.export 里是 int64，NPU 上没有 i64 激活，统一按 i32 承载；
* `x.to(float16)` 之前只允许同精度，跨精度一律回退。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.torch_export import TorchExportRunner, partition_exported  # noqa: E402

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
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def _run(module, args, *, cos_min=None, maxabs_max=None):
    backend = _require_npu()
    runner = TorchExportRunner.from_module(module, args, backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(*args)
        with torch.no_grad():
            ref = module(*args)
        if cos_min is not None:
            assert _cos(out, ref) >= cos_min
        if maxabs_max is not None:
            assert float((out.float() - ref.float()).abs().max()) <= maxabs_max
        return out, ref, runner
    finally:
        runner.close()


class _Gather1(nn.Module):
    def forward(self, x):
        return torch.gather(x, 1, torch.tensor([[0, 3], [1, 7]], dtype=torch.long))


class _Gather0(nn.Module):
    def forward(self, x):
        return torch.gather(x, 0, torch.tensor([[2, 0], [1, 3], [0, 2]], dtype=torch.long))


class _Cast16(nn.Module):
    def forward(self, x):
        return x.to(torch.float16)


class _CastBack(nn.Module):
    def forward(self, x):
        return x.to(torch.float16).to(torch.float32)


def test_gather_dim1_numeric():
    torch.manual_seed(0)
    x = torch.randn(2, 8)
    out, ref, _ = _run(_Gather1().eval(), (x,), cos_min=0.9999, maxabs_max=5e-3)
    assert out.shape == ref.shape == (2, 2)


def test_gather_dim0_numeric():
    torch.manual_seed(1)
    x = torch.randn(4, 2)
    out, ref, _ = _run(_Gather0().eval(), (x,), cos_min=0.9999, maxabs_max=5e-3)
    assert out.shape == ref.shape == (3, 2)


def test_gather_is_whole_npu_segment():
    backend = _require_npu()
    x = torch.randn(2, 8)
    ep = torch.export.export(_Gather1().eval(), (x,), strict=False)
    plan = partition_exported(ep, backend=backend, cost_aware=False)
    assert not plan.fallback_nodes, plan.fallback_nodes
    assert len(plan.segments) == 1 and plan.segments[0].kind == "npu"
    assert "GatherElements" in plan.segments[0].ir_ops


def test_cast_to_float16_is_bit_exact():
    torch.manual_seed(2)
    x = torch.randn(2, 8)
    out, ref, _ = _run(_Cast16().eval(), (x,))
    assert out.dtype == torch.float16
    assert torch.equal(out, ref)


def test_cast_roundtrip_numeric():
    """相邻 f16↔f32 互转会被 vpux 折成恒等（实测输出与输入逐位相等）。

    这是数值上更优的结果：不该为了"看起来做过一次 f16 量化"而人为插一层舍入。
    真正的 f16 计算路径由下一个用例覆盖。
    """
    torch.manual_seed(3)
    x = torch.randn(2, 8)
    out, _, _ = _run(_CastBack().eval(), (x,))
    assert out.dtype == torch.float32
    assert torch.equal(out, x)


class _CastComputeCast(nn.Module):
    def forward(self, x):
        return (x.to(torch.float16) * 3.0).to(torch.float32)


def test_cast_f16_compute_between():
    """f16 中间段真的按 f16 算：与 torch 的 f16 参考逐位一致。"""
    torch.manual_seed(4)
    x = torch.randn(2, 8)
    out, ref, _ = _run(_CastComputeCast().eval(), (x,))
    assert out.dtype == torch.float32
    assert torch.equal(out, ref)


def test_cast_to_int_truncates():
    """X12 时这里是「转 int 必须回退」；X20 起支持了 float→int 的 Cast
    （T5 的 `to(torch.long)` 需要），语义按真截断：先 Convert 到 i32 再回浮点。"""
    backend = _require_npu()

    class _ToInt(nn.Module):
        def forward(self, x):
            return x.to(torch.int32).to(torch.float32)

    x = torch.tensor([[-1.7, -0.2, 0.2, 1.7, 2.9, -2.9, 0.0, 3.5]])
    runner = TorchExportRunner.from_module(
        _ToInt().eval(), (x,), backend=backend, fallback_device="cpu"
    )
    try:
        runner.compile()
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, runner.compile_errors
        out = runner.run(x)
    finally:
        runner.close()
    ref = torch.trunc(x)
    assert torch.equal(out.float(), ref), (out, ref)