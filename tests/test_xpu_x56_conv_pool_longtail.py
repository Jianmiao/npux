"""X56：卷积/池化长尾形态全 NPU 对拍。

覆盖 conv3d padding="same"、conv1d/2d 字符串 padding + 分组、conv_transpose2d
groups>1 / dilation>1、max_pool1d/2d dilation>1，以及混合链路。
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
    assert float((out.float() - ref.float()).abs().max()) / scale <= 3e-3
    for op in ir_must:
        assert op in ir_ops, (op, ir_ops)
    return out, ref, ir_ops


@pytest.mark.parametrize(
    "cin,cout,k,s,p,dil,g,shape",
    [
        (4, 4, (3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), 1, (1, 4, 4, 4, 4)),
        (4, 4, (2, 2, 2), (1, 1, 1), (1, 1, 1), (1, 1, 1), 1, (1, 4, 4, 4, 4)),
        (4, 6, (3, 3, 3), (1, 1, 1), (2, 1, 1), (2, 1, 1), 2, (1, 4, 5, 5, 5)),
    ],
)
def test_x56_conv3d_same_padding_all_npu(cin, cout, k, s, p, dil, g, shape):
    torch.manual_seed(0)
    # padding=p 仅为构造参数占位，实际走字符串 "same"。
    mod = torch.nn.Conv3d(cin, cout, k, stride=s, padding="same", dilation=dil, groups=g)
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("Pad", "Conv"))


@pytest.mark.parametrize(
    "cin,cout,k,padding,dil,g,shape",
    [
        (4, 4, 3, "same", 1, 1, (1, 4, 6, 6)),
        (4, 4, 2, "same", 1, 1, (1, 4, 5, 5)),
        (4, 6, 3, "same", 2, 2, (1, 4, 6, 6)),
        (4, 6, 3, 1, 1, 2, (1, 4, 6, 6)),
        (4, 4, 3, "valid", 1, 1, (1, 4, 6, 6)),
    ],
)
def test_x56_conv2d_padding_groups_all_npu(cin, cout, k, padding, dil, g, shape):
    torch.manual_seed(0)
    mod = torch.nn.Conv2d(cin, cout, k, padding=padding, dilation=dil, groups=g)
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("Conv",))


@pytest.mark.parametrize(
    "cin,cout,k,s,padding,dil,g,length,ir_must",
    [
        (4, 4, 3, 1, "same", 1, 1, 7, ("Pad", "MatMul")),
        (4, 4, 2, 1, "same", 1, 1, 7, ("Pad", "MatMul")),
        (4, 6, 3, 1, "same", 2, 2, 7, ("Pad", "MatMul")),
        (4, 4, 3, 1, 2, 2, 4, 7, ("Pad", "Mul")),
        (4, 6, 3, 2, 1, 2, 2, 9, ("Pad", "MatMul")),
    ],
)
def test_x56_conv1d_padding_groups_dilation_all_npu(
        cin, cout, k, s, padding, dil, g, length, ir_must):
    torch.manual_seed(0)
    mod = torch.nn.Conv1d(
        cin, cout, k, stride=s, padding=padding, dilation=dil, groups=g)
    x = torch.randn(1, cin, length) * 0.5
    _check(mod, x, ir_must=ir_must)


@pytest.mark.parametrize(
    "cin,cout,k,s,p,op,dil,g,shape",
    [
        (4, 4, 2, 2, 0, 0, 1, 2, (1, 4, 4, 4)),
        (4, 4, 3, 1, 0, 0, 2, 1, (1, 4, 5, 5)),
        (4, 6, 3, 2, 1, 1, 2, 2, (1, 4, 5, 5)),
    ],
)
def test_x56_conv_transpose2d_groups_dilation_all_npu(cin, cout, k, s, p, op, dil, g, shape):
    torch.manual_seed(0)
    mod = torch.nn.ConvTranspose2d(
        cin, cout, k, stride=s, padding=p, output_padding=op, dilation=dil, groups=g)
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("ConvTranspose",))


@pytest.mark.parametrize(
    "k,s,p,d,ceil,length",
    [
        (2, 1, 0, 2, False, 6),
        (3, 2, 1, 2, False, 8),
        (2, 2, 1, 2, True, 7),
    ],
)
def test_x56_max_pool1d_dilation_all_npu(k, s, p, d, ceil, length):
    torch.manual_seed(0)
    mod = torch.nn.MaxPool1d(k, stride=s, padding=p, dilation=d, ceil_mode=ceil)
    x = torch.randn(1, 2, length) * 0.5
    _check(mod, x, ir_must=("Gather", "Max"))


@pytest.mark.parametrize(
    "k,s,p,d,ceil,shape",
    [
        ((2, 2), (1, 1), (0, 0), (2, 2), False, (1, 2, 6, 6)),
        ((3, 3), (2, 2), (1, 1), (2, 2), True, (1, 2, 7, 7)),
        ((2, 3), (1, 2), (1, 0), (2, 3), False, (1, 2, 6, 8)),
    ],
)
def test_x56_max_pool2d_dilation_all_npu(k, s, p, d, ceil, shape):
    torch.manual_seed(0)
    mod = torch.nn.MaxPool2d(k, stride=s, padding=p, dilation=d, ceil_mode=ceil)
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("Gather", "Max"))


class _ConvPoolChain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 6, 3, padding="same", groups=2)
        self.up = torch.nn.ConvTranspose2d(
            6, 6, 3, stride=2, padding=1, output_padding=1, dilation=2, groups=2)
        self.pool = torch.nn.MaxPool2d(2, stride=1, dilation=2)

    def forward(self, x):
        return self.pool(self.up(self.conv(x)))


def test_x56_conv_pool_chain_all_npu():
    torch.manual_seed(0)
    mod = _ConvPoolChain()
    x = torch.randn(1, 4, 5, 5) * 0.5
    _check(mod, x, ir_must=("Pad", "Conv", "ConvTranspose", "Gather", "Max"))