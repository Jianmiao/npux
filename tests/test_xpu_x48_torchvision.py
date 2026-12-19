"""X48：torchvision 经典 / 现代视觉架构 21 模型整模型测试。"""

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
    "alexnet",
    "vgg11_bn",
    "densenet121",
    "squeezenet1_0",
    "shufflenet_v2_x0_5",
    "mnasnet0_5",
    "efficientnet_b0",
    "efficientnet_v2_s",
    "regnet_y_400mf",
    "resnext50_32x4d",
    "wide_resnet50_2",
    "convnext_tiny",
    "googlenet",
    "inception_v3",
    "swin_t",
    "swin_v2_t",
    "vit_b_16",
    "maxvit_t",
    "lraspp_mobilenet_v3_large",
    "deeplabv3_mobilenet_v3_large",
    "fcn_resnet50",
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
    path = ROOT / "bench" / "x48_torchvision_sweep.py"
    spec = importlib.util.spec_from_file_location("x48_torchvision_sweep", path)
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
def test_x48_torchvision_case_all_npu(name: str):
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


class _UnflattenSwapAxes(torch.nn.Module):
    def forward(self, x):
        y = x.unflatten(1, (2, 4))
        return y.swapaxes(1, 2)


def test_x48_unflatten_and_swapaxes_all_npu():
    """torchvision ViT 的 unflatten、MaxViT 的 swapaxes 单独回归。"""
    torch.manual_seed(0)
    module = _UnflattenSwapAxes().eval()
    x = torch.randn(2, 8, 5)
    with torch.no_grad():
        ref = module(x)
    out, ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape
    assert "Transpose" in ir_ops and "Reshape" in ir_ops, ir_ops
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 1e-2


class _AdaptiveOversample(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.adaptive_avg_pool2d(x, (5, 7))


def test_x48_adaptive_avg_pool2d_output_larger_than_input():
    """AlexNet/VGG 小输入路径：2×3 → 5×7（每箱 floor/ceil 重复分箱）。"""
    torch.manual_seed(0)
    module = _AdaptiveOversample().eval()
    x = torch.randn(1, 2, 2, 3)
    with torch.no_grad():
        ref = module(x)
    out, _ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape == (1, 2, 5, 7)
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 2e-2


class _CloneZeroBias(torch.nn.Module):
    """Swin V2 形态：clone(param) → slice → zero_() → linear 读基张量。"""

    def __init__(self, out_features: int = 8, in_features: int = 4):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features) * 0.05)
        self.bias = torch.nn.Parameter(torch.randn(out_features) * 0.05)

    def forward(self, x):
        b = self.bias.clone()
        half = b.numel() // 2
        b[half:].zero_()
        return torch.nn.functional.linear(x, self.weight, b)


def test_x48_live_view_zero_inplace_not_dropped():
    """死代码清理不能删掉 clone 视图上的 zero_（否则 key/后段 bias 未清零）。"""
    torch.manual_seed(0)
    module = _CloneZeroBias().eval()
    # 让后段 bias 明显非零，若 zero_ 丢失会显著算错。
    with torch.no_grad():
        module.bias[4:] = 5.0
    x = torch.randn(3, 4)
    with torch.no_grad():
        ref = module(x)
    out, _ir_ops = _run_all_npu(module, (x,))
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 2e-2