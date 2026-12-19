"""X52：3D 池化（max/avg/adaptive）与 ConvTranspose1d 全 NPU 对拍测试。"""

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
        return out, list(runner.plan.segments[0].ir_ops)
    finally:
        runner.close()


def _check(module, x, ir_must=()):
    module = module.eval()
    with torch.no_grad():
        ref = module(x)
    out, ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert _cos(out, ref) >= 0.9999
    scale = max(float(ref.abs().max()), 1e-6)
    assert float((out.float() - ref.float()).abs().max()) / scale <= 2.5e-3, (
        float((out.float() - ref.float()).abs().max()), scale)
    for op in ir_must:
        assert op in ir_ops, (op, ir_ops)
    return out, ref, ir_ops


@pytest.mark.parametrize(
    "kernel,stride,padding,ceil,shape",
    [
        ((2, 2, 2), (2, 2, 2), 0, False, (1, 2, 4, 4, 4)),
        ((3, 2, 2), (2, 1, 2), (1, 0, 1), False, (1, 2, 5, 4, 5)),
        ((2, 2, 2), (2, 2, 2), 0, True, (1, 2, 5, 5, 5)),
        ((2, 2, 2), (1, 2, 1), 1, True, (1, 1, 5, 4, 5)),
    ],
)
def test_x52_max_pool3d_all_npu(kernel, stride, padding, ceil, shape):
    torch.manual_seed(0)
    mod = torch.nn.MaxPool3d(kernel, stride=stride, padding=padding, ceil_mode=ceil)
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("MaxPool", "Max"))


@pytest.mark.parametrize(
    "kernel,stride,padding,ceil,cip,div,shape",
    [
        ((2, 2, 2), (2, 2, 2), 0, False, True, None, (1, 2, 4, 4, 4)),
        ((3, 3, 3), (2, 2, 2), 1, False, False, None, (1, 1, 5, 5, 5)),
        ((3, 3, 3), (2, 2, 2), 1, False, True, None, (1, 1, 5, 5, 5)),
        ((2, 2, 2), (2, 2, 2), 0, True, False, None, (1, 1, 5, 5, 5)),
        ((2, 2, 2), (2, 2, 2), 1, True, True, None, (1, 1, 4, 4, 4)),
        ((2, 2, 2), (2, 2, 2), 0, False, False, 7, (1, 1, 4, 4, 4)),
    ],
)
def test_x52_avg_pool3d_all_npu(kernel, stride, padding, ceil, cip, div, shape):
    torch.manual_seed(0)
    mod = torch.nn.AvgPool3d(
        kernel, stride=stride, padding=padding, ceil_mode=ceil,
        count_include_pad=cip, divisor_override=div,
    )
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("AveragePool",))


@pytest.mark.parametrize(
    "out_size,shape",
    [
        (1, (1, 2, 4, 5, 6)),
        ((2, 2, 2), (1, 2, 4, 6, 8)),
        ((2, 3, 2), (1, 2, 5, 7, 6)),
        ((3, 2, 4), (1, 1, 5, 5, 7)),
    ],
)
def test_x52_adaptive_avg_pool3d_all_npu(out_size, shape):
    torch.manual_seed(0)
    mod = torch.nn.AdaptiveAvgPool3d(out_size)
    x = torch.randn(*shape) * 0.5
    _check(mod, x)


@pytest.mark.parametrize(
    "cin,cout,kernel,stride,padding,out_pad,groups,bias,shape",
    [
        (2, 3, 3, 1, 0, 0, 1, True, (1, 2, 6)),
        (2, 4, 4, 2, 1, 1, 1, True, (1, 2, 5)),
        (2, 3, 2, 2, 0, 0, 1, False, (2, 2, 5)),
        (2, 3, 3, 3, 1, 2, 1, True, (1, 2, 4)),
    ],
)
def test_x52_conv_transpose1d_all_npu(cin, cout, kernel, stride, padding, out_pad, groups, bias, shape):
    torch.manual_seed(0)
    mod = torch.nn.ConvTranspose1d(
        cin, cout, kernel, stride=stride, padding=padding, output_padding=out_pad,
        groups=groups, bias=bias,
    )
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("ConvTranspose",))


@pytest.mark.parametrize(
    "cin,cout,kernel,stride,padding,out_pad,dilation,bias,shape",
    [
        (2, 3, (2, 2, 2), (1, 1, 1), (0, 0, 0), (0, 0, 0), 1, True, (1, 2, 3, 3, 3)),
        (1, 2, (3, 3, 3), (2, 2, 2), (1, 1, 1), (1, 1, 1), 1, True, (1, 1, 3, 4, 5)),
        (2, 2, (2, 3, 2), (2, 1, 2), (0, 1, 0), (1, 0, 1), 1, False, (2, 2, 3, 4, 3)),
        (1, 2, (3, 3, 3), (1, 1, 1), (0, 0, 0), (0, 0, 0), 2, True, (1, 1, 3, 3, 3)),
    ],
)
def test_x52_conv_transpose3d_all_npu(cin, cout, kernel, stride, padding, out_pad, dilation, bias, shape):
    torch.manual_seed(0)
    mod = torch.nn.ConvTranspose3d(
        cin, cout, kernel, stride=stride, padding=padding, output_padding=out_pad,
        dilation=dilation, groups=1, bias=bias,
    )
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("Conv",))


class _Pool3dBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = torch.nn.MaxPool3d(2, stride=2)
        self.norm = torch.nn.Conv3d(2, 2, 1, bias=True)

    def forward(self, x):
        y = self.pool(x)
        return self.norm(y)


class _Mini3DUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.down = torch.nn.Conv3d(1, 2, 3, padding=1)
        self.pool = torch.nn.MaxPool3d(2, stride=2)
        self.mid = torch.nn.Conv3d(2, 2, 3, padding=1)
        self.up = torch.nn.ConvTranspose3d(2, 2, 2, stride=2)
        self.head = torch.nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        y = self.mid(self.pool(self.down(x)))
        return self.head(self.up(y))


def test_x52_3d_unet_mini_all_npu():
    torch.manual_seed(0)
    mod = _Mini3DUNet().eval()
    x = torch.randn(1, 1, 8, 8, 8) * 0.5
    _check(mod, x, ir_must=("MaxPool", "Conv", "ReduceMean"))


def test_x52_pool3d_chain_all_npu():
    torch.manual_seed(0)
    mod = _Pool3dBlock().eval()
    x = torch.randn(1, 2, 6, 6, 6) * 0.5
    _check(mod, x, ir_must=("MaxPool", "Conv"))