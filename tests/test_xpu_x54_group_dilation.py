"""X54：分组 Conv3d / ConvTranspose1d / ConvTranspose3d 与时间轴膨胀 MaxPool3d 全 NPU 对拍。"""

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


class _Chain3D(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.ConvTranspose3d(4, 4, 2, stride=2, groups=2)
        self.conv = torch.nn.Conv3d(4, 4, 2, padding=0, groups=2)
        self.pool = torch.nn.MaxPool3d((2, 2, 2), stride=(1, 2, 2), dilation=(2, 1, 1))

    def forward(self, x):
        y = self.up(x)
        y = self.conv(y)
        return self.pool(y)


@pytest.mark.parametrize(
    "cin,cout,k,s,p,dil,g,shape",
    [
        (4, 4, (2, 2, 2), (1, 1, 1), (0, 0, 0), (1, 1, 1), 2, (1, 4, 3, 3, 3)),
        (4, 4, (3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), 4, (1, 4, 3, 3, 3)),
        (4, 6, (2, 2, 2), (1, 2, 2), (1, 0, 1), (2, 1, 1), 2, (1, 4, 4, 4, 4)),
    ],
)
def test_x54_conv3d_groups_all_npu(cin, cout, k, s, p, dil, g, shape):
    torch.manual_seed(0)
    mod = torch.nn.Conv3d(cin, cout, k, stride=s, padding=p, dilation=dil, groups=g)
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("Conv",))


@pytest.mark.parametrize(
    "cin,cout,k,s,p,op,dil,g,length",
    [
        (4, 6, 3, 2, 1, 1, 1, 2, 5),
        (3, 4, 3, 1, 0, 0, 2, 1, 4),
        (4, 6, 3, 2, 1, 1, 2, 2, 5),
    ],
)
def test_x54_conv_transpose1d_groups_dilation_all_npu(cin, cout, k, s, p, op, dil, g, length):
    torch.manual_seed(0)
    mod = torch.nn.ConvTranspose1d(
        cin, cout, k, stride=s, padding=p, output_padding=op, dilation=dil, groups=g)
    x = torch.randn(1, cin, length) * 0.5
    _check(mod, x, ir_must=("ConvTranspose",))


@pytest.mark.parametrize(
    "cin,cout,k,s,p,op,dil,g,depth,side",
    [
        (4, 4, 2, 2, 0, 0, 1, 2, 2, 2),
        (4, 6, 3, 1, 1, 0, 1, 2, 3, 3),
    ],
)
def test_x54_conv_transpose3d_groups_all_npu(cin, cout, k, s, p, op, dil, g, depth, side):
    torch.manual_seed(0)
    mod = torch.nn.ConvTranspose3d(
        cin, cout, k, stride=s, padding=p, output_padding=op, dilation=dil, groups=g)
    x = torch.randn(1, cin, depth, side, side) * 0.5
    _check(mod, x, ir_must=("Conv", "Transpose"))


@pytest.mark.parametrize(
    "k,s,p,dil,ceil,shape",
    [
        ((2, 2, 2), (1, 2, 2), (0, 0, 0), (2, 1, 1), False, (1, 2, 5, 4, 4)),
        ((2, 2, 2), (2, 2, 2), (1, 0, 0), (2, 1, 1), True, (1, 1, 6, 4, 4)),
        ((2, 2, 2), (1, 1, 1), (0, 0, 0), (1, 2, 2), False, (1, 2, 4, 4, 4)),
        ((2, 2, 2), (2, 2, 2), (0, 1, 1), (1, 2, 2), True, (1, 1, 5, 5, 5)),
    ],
)
def test_x54_max_pool3d_dilation_all_npu(k, s, p, dil, ceil, shape):
    torch.manual_seed(0)
    mod = torch.nn.MaxPool3d(k, stride=s, padding=p, dilation=dil, ceil_mode=ceil)
    x = torch.randn(*shape) * 0.5
    _check(mod, x, ir_must=("Max",))


def test_x54_3d_chain_all_npu():
    torch.manual_seed(0)
    mod = _Chain3D()
    x = torch.randn(1, 4, 2, 3, 3) * 0.5
    _check(mod, x, ir_must=("Conv", "MaxPool"))