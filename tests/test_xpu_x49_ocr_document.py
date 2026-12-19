"""X49：OCR / 文档视觉 9 架构整模型 + 本轮新增 lowering 回归测试。"""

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
    "donut_swin",
    "pix2struct_vision",
    "pp_ocrv5_mobile_rec",
    "pp_ocrv5_server_rec",
    "uvdoc",
    "got_ocr2_vision",
    "florence2_vision",
    "glm_ocr_vision",
    "lighton_ocr_vision",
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
    path = ROOT / "bench" / "x49_ocr_document_sweep.py"
    spec = importlib.util.spec_from_file_location("x49_ocr_document_sweep", path)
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
def test_x49_ocr_document_case_all_npu(name: str):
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


class _PreluNet(torch.nn.Module):
    def __init__(self, channels: int, scalar: bool):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.tensor([0.25]) if scalar else torch.linspace(0.1, 0.4, channels)
        )

    def forward(self, x):
        return torch.nn.functional.prelu(x, self.weight)


def test_x49_prelu_scalar_and_channel_all_npu():
    """UVDoc PReLU：标量 weight 走 LeakyRelu，逐通道走分解。"""
    torch.manual_seed(0)
    x = torch.randn(1, 4, 3, 3)
    for scalar in (True, False):
        module = _PreluNet(4, scalar).eval()
        with torch.no_grad():
            ref = module(x)
        out, ir_ops = _run_all_npu(module, (x,))
        assert _cos(out, ref) >= 0.9999
        assert float((out.float() - ref.float()).abs().max()) <= 1e-2
        if scalar:
            assert "LeakyRelu" in ir_ops, ir_ops


class _UpsampleLinear1dNet(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.interpolate(x, size=7, mode="linear", align_corners=False)


def test_x49_upsample_linear1d_all_npu():
    """GOT-OCR2 Vision 的 upsample_linear1d.vec。"""
    torch.manual_seed(0)
    module = _UpsampleLinear1dNet().eval()
    x = torch.randn(1, 4, 5)
    with torch.no_grad():
        ref = module(x)
    out, _ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape == (1, 4, 7)
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 1e-2


class _OuterNet(torch.nn.Module):
    def forward(self, a, b):
        return torch.outer(a, b)


def test_x49_outer_all_npu():
    """GLM-OCR 旋转位置编码的 torch.outer。"""
    torch.manual_seed(0)
    module = _OuterNet().eval()
    a = torch.randn(4)
    b = torch.randn(4)
    with torch.no_grad():
        ref = module(a, b)
    out, ir_ops = _run_all_npu(module, (a, b))
    assert out.shape == ref.shape == (4, 4)
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 1e-2
    assert "Expand" in ir_ops and "Mul" in ir_ops, ir_ops


class _Conv3dPatchNet(torch.nn.Module):
    """GLM-OCR patch_embed：整块 Conv3d（kernel==输入空间、stride==kernel）。"""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(3, 5, kernel_size=(2, 2, 2), stride=(2, 2, 2), bias=True)

    def forward(self, x):
        return self.conv(x)


def test_x49_conv3d_whole_patch_all_npu():
    torch.manual_seed(0)
    module = _Conv3dPatchNet().eval()
    x = torch.randn(4, 3, 2, 2, 2)
    with torch.no_grad():
        ref = module(x)
    out, ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape == (4, 5, 1, 1, 1)
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 1e-2
    assert "MatMul" in ir_ops and "Reshape" in ir_ops, ir_ops


class _SdpaGqaNoopNet(torch.nn.Module):
    def forward(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, enable_gqa=True, scale=0.5)


def test_x49_sdpa_enable_gqa_noop_all_npu():
    """GLM-OCR sdpa wrapper 透传 enable_gqa=True 但 q/k/v head 数相同。"""
    torch.manual_seed(0)
    module = _SdpaGqaNoopNet().eval()
    q = torch.randn(1, 2, 8, 4)
    k = torch.randn(1, 2, 8, 4)
    v = torch.randn(1, 2, 8, 4)
    with torch.no_grad():
        ref = module(q, k, v)
    out, _ir_ops = _run_all_npu(module, (q, k, v))
    assert out.shape == ref.shape
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 1e-2


class _ConstBroadcastReduceAdd(torch.nn.Module):
    """Pix2Struct 形态：全形状常量 + Reduce 衍生的小形状动态张量广播 Add。"""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(16) * 0.1)

    def forward(self, x):
        c = torch.full((1, 2, 16, 16), 0.25, dtype=x.dtype)
        mask = (x.sum(dim=-1) * self.weight).reshape(1, 1, 1, 16)
        return c + mask


def test_x49_const_broadcast_reduce_add_all_npu():
    torch.manual_seed(0)
    module = _ConstBroadcastReduceAdd().eval()
    x = torch.randn(1, 1, 16, 16)
    with torch.no_grad():
        ref = module(x)
    out, ir_ops = _run_all_npu(module, (x,))
    assert out.shape == ref.shape
    assert _cos(out, ref) >= 0.9999
    assert float((out.float() - ref.float()).abs().max()) <= 1e-2
    assert "Expand" in ir_ops and "Add" in ir_ops, ir_ops