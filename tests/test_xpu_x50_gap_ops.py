"""X50：高频缺口算子（通用 im2col/col2im、sort/argsort、scatter_.src、empty）回归测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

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
        seg = runner.plan.segments[0]
        return out, list(seg.ir_ops)
    finally:
        runner.close()


class _UnfoldNet(torch.nn.Module):
    def __init__(self, kernel, dilation, padding, stride):
        super().__init__()
        self.kernel = kernel
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        return F.unfold(x, kernel_size=self.kernel, dilation=self.dilation,
                        padding=self.padding, stride=self.stride)


class _FoldNet(torch.nn.Module):
    def __init__(self, output_size, kernel, dilation, padding, stride):
        super().__init__()
        self.output_size = output_size
        self.kernel = kernel
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        return F.fold(x, output_size=self.output_size, kernel_size=self.kernel,
                      dilation=self.dilation, padding=self.padding, stride=self.stride)


@pytest.mark.parametrize(
    "kernel,dilation,padding,stride",
    [
        ((2, 2), (1, 1), (0, 0), (2, 2)),
        ((3, 3), (1, 1), (1, 1), (1, 1)),
        ((3, 3), (2, 2), (2, 2), (2, 2)),
    ],
)
def test_x50_im2col_general_all_npu(kernel, dilation, padding, stride):
    torch.manual_seed(0)
    module = _UnfoldNet(kernel, dilation, padding, stride).eval()
    x = torch.randn(1, 3, 8, 8) * 0.5
    with torch.no_grad():
        ref = module(x)
    out, _ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape
    assert _cos(out, ref) >= 0.9999
    scale = max(float(ref.abs().max()), 1e-6)
    assert float((out.float() - ref.float()).abs().max()) / scale <= 1e-2


@pytest.mark.parametrize(
    "kernel,dilation,padding,stride,overlap",
    [
        ((2, 2), (1, 1), (0, 0), (2, 2), False),
        ((3, 3), (1, 1), (1, 1), (1, 1), True),
        ((3, 3), (2, 2), (2, 2), (2, 2), True),
    ],
)
def test_x50_col2im_general_all_npu(kernel, dilation, padding, stride, overlap):
    torch.manual_seed(1)
    x = torch.randn(1, 3, 8, 8) * 0.5
    col = F.unfold(x, kernel_size=kernel, dilation=dilation, padding=padding, stride=stride)
    module = _FoldNet((8, 8), kernel, dilation, padding, stride).eval()
    with torch.no_grad():
        ref = module(col)
    out, _ir_ops = _run_all_npu(module, (col,))
    assert out.shape == ref.shape
    assert _cos(out, ref) >= 0.9999
    scale = max(float(ref.abs().max()), 1e-6)
    assert float((out.float() - ref.float()).abs().max()) / scale <= 5e-3
    if overlap:
        assert "Add" in _ir_ops


class _SortNet(torch.nn.Module):
    def __init__(self, dim, descending, stable=False, argsort=False):
        super().__init__()
        self.dim = dim
        self.descending = descending
        self.stable = stable
        self.argsort = argsort

    def forward(self, x):
        if self.argsort:
            return torch.argsort(x, dim=self.dim, descending=self.descending)
        if self.stable:
            return torch.sort(x, dim=self.dim, descending=self.descending, stable=True)
        return torch.sort(x, dim=self.dim, descending=self.descending)


@pytest.mark.parametrize(
    "dim,descending,argsort,stable,int_input",
    [
        (-1, False, True, False, False),
        (-1, True, True, False, False),
        (0, False, True, False, False),
        (-1, False, False, False, False),
        (-1, True, False, False, False),
        (-1, False, False, True, False),
        (-1, False, True, False, True),
    ],
)
def test_x50_sort_argsort_all_npu(dim, descending, argsort, stable, int_input):
    torch.manual_seed(0)
    if int_input:
        x = torch.tensor([[3, 1, 4, 0, 2], [5, 9, 6, 8, 7]], dtype=torch.int64)
    else:
        x = torch.tensor([[1.5, -2.0, 4.0, 0.5, 3.0], [9.0, 7.0, 8.0, 1.0, 2.0]])
    module = _SortNet(dim, descending, stable, argsort).eval()
    with torch.no_grad():
        ref = module(x)
    out, ir_ops = _run_all_npu(module, (x,))
    assert "TopK" in ir_ops, ir_ops
    if argsort:
        assert torch.equal(out.long(), ref.long())
    else:
        assert isinstance(out, tuple) and len(out) == 2
        assert out[0].shape == ref[0].shape and out[1].shape == ref[1].shape
        if int_input:
            assert torch.equal(out[0].long(), ref[0].long())
        else:
            assert float((out[0].float() - ref[0].float()).abs().max()) <= 1e-3
        assert torch.equal(out[1].long(), ref[1].long())


class _ScatterNet(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, idx, src):
        return x.clone().scatter_(self.dim, idx, src)


@pytest.mark.parametrize("dtype,perm", [(torch.float32, True), (torch.int64, True), (torch.float32, False)])
def test_x50_scatter_src_all_npu(dtype, perm):
    torch.manual_seed(0)
    if perm:
        x = torch.arange(24, dtype=dtype).reshape(2, 3, 4) * 0.25
        if dtype == torch.int64:
            x = torch.zeros(2, 3, 4, dtype=dtype)
        idx = torch.tensor([
            [[2, 0, 3, 1], [1, 3, 0, 2], [3, 2, 1, 0]],
            [[0, 1, 2, 3], [2, 3, 1, 0], [1, 0, 3, 2]],
        ])
        src = torch.arange(24, dtype=dtype).reshape(2, 3, 4)
    else:
        x = torch.zeros(1, 3, dtype=dtype)
        idx = torch.tensor([[1, 1, 0]])
        src = torch.tensor([[2.0, 5.0, 7.0]], dtype=dtype)
    module = _ScatterNet(-1).eval()
    with torch.no_grad():
        ref = module(x, idx, src)
    out, _ir_ops = _run_all_npu(module, (x, idx, src))
    if dtype == torch.int64:
        assert torch.equal(out.long(), ref.long())
    else:
        assert float((out.float() - ref.float()).abs().max()) <= 1e-3


class _EmptyScatterNet(torch.nn.Module):
    """模拟 Reformer LSH：uninitialized buffer + scatter_.src 全量写入。"""

    def forward(self, idx, src):
        out = torch.empty((1, 2, 4), dtype=torch.int64)
        out.scatter_(-1, idx, src)
        return out


def test_x50_empty_then_scatter_all_npu():
    torch.manual_seed(0)
    idx = torch.argsort(torch.tensor([[[3, 1, 0, 2], [0, 2, 3, 1]]]), dim=-1)
    src = torch.arange(4, dtype=torch.int64).view(1, 1, 4).expand(1, 2, 4).contiguous()
    module = _EmptyScatterNet().eval()
    with torch.no_grad():
        ref = module(idx, src)
    out, ir_ops = _run_all_npu(module, (idx, src))
    assert torch.equal(out.long(), ref.long())
    assert "Expand" in ir_ops and "Cast" in ir_ops and "Clip" in ir_ops, ir_ops


class _MobileViTV2Mini(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import MobileViTV2Config, MobileViTV2Model
        cfg = MobileViTV2Config(
            image_size=64, num_channels=3, hidden_size=64,
            num_attention_heads=4, num_hidden_layers=2, intermediate_size=128,
        )
        self.backbone = MobileViTV2Model(cfg)

    def forward(self, x):
        out = self.backbone(x)
        return out.last_hidden_state


def test_x50_mobilevitv2_mini_all_npu():
    torch.manual_seed(0)
    module = _MobileViTV2Mini().eval()
    with torch.no_grad():
        for p in module.parameters():
            if p.dtype.is_floating_point:
                p.normal_(0, 0.05)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        ref = module(x)
    out, _ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape
    assert _cos(out, ref) >= 0.9999
    scale = max(float(ref.abs().max()), 1e-6)
    assert float((out.float() - ref.float()).abs().max()) / scale <= 2e-3