"""X51：通用 Conv3d（按时间核拆 Conv2D 求和）+ VideoMAE / Vivit 微型整模型回归测试。"""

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


class _Conv3dNet(torch.nn.Module):
    def __init__(self, cin, cout, kernel, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv = torch.nn.Conv3d(
            cin, cout, kernel, stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        return self.conv(x)


@pytest.mark.parametrize(
    "cin,cout,kernel,stride,padding,dilation,bias,shape",
    [
        (3, 4, (2, 2, 2), (2, 2, 2), 0, 1, True, (1, 3, 4, 4, 4)),
        (2, 5, (3, 3, 3), (1, 1, 1), 1, 1, True, (1, 2, 4, 5, 6)),
        (2, 3, (3, 3, 3), (2, 2, 2), 2, 2, False, (1, 2, 4, 5, 6)),
        (2, 4, (2, 2, 2), (1, 2, 2), 0, 1, True, (1, 2, 4, 5, 6)),
    ],
)
def test_x51_conv3d_general_all_npu(cin, cout, kernel, stride, padding, dilation, bias, shape):
    torch.manual_seed(0)
    module = _Conv3dNet(cin, cout, kernel, stride, padding, dilation, bias).eval()
    x = torch.randn(*shape) * 0.5
    with torch.no_grad():
        ref = module(x)
    out, ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape
    assert _cos(out, ref) >= 0.9999
    scale = max(float(ref.abs().max()), 1e-6)
    assert float((out.float() - ref.float()).abs().max()) / scale <= 2e-3
    assert "Conv" in ir_ops and "Add" in ir_ops, ir_ops


class _LastState(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        out = self.backbone(x)
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            return out.last_hidden_state
        if isinstance(out, dict):
            return next(iter(out.values()))
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


def _init_small(module):
    with torch.no_grad():
        for p in module.parameters():
            if p.dtype.is_floating_point:
                p.normal_(0, 0.05)


def test_x51_videomae_mini_all_npu():
    from transformers import VideoMAEConfig, VideoMAEModel

    torch.manual_seed(0)
    cfg = VideoMAEConfig(
        image_size=16, patch_size=4, num_channels=3, num_frames=4,
        tubelet_size=2, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=64, use_mean_pooling=True,
    )
    module = _LastState(VideoMAEModel(cfg)).eval()
    _init_small(module)
    x = torch.randn(1, 4, 3, 16, 16)
    with torch.no_grad():
        ref = module(x)
    out, ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape
    assert _cos(out, ref) >= 0.9999
    scale = max(float(ref.abs().max()), 1e-6)
    assert float((out.float() - ref.float()).abs().max()) / scale <= 2e-3
    assert "Conv" in ir_ops, ir_ops


def test_x51_vivit_mini_all_npu():
    from transformers import VivitConfig, VivitModel

    torch.manual_seed(0)
    cfg = VivitConfig(
        image_size=16, num_frames=4, num_channels=3, tubelet_size=[2, 4, 4],
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64,
    )
    module = _LastState(VivitModel(cfg)).eval()
    _init_small(module)
    x = torch.randn(1, 4, 3, 16, 16)
    with torch.no_grad():
        ref = module(x)
    out, ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape
    assert _cos(out, ref) >= 0.9999
    scale = max(float(ref.abs().max()), 1e-6)
    assert float((out.float() - ref.float()).abs().max()) / scale <= 2e-3
    assert "Conv" in ir_ops, ir_ops