"""X59：归一化 / 激活 / 数学与量化长尾。

覆盖：
- 激活：softshrink / hardshrink / celu / relu6
- 数学：erfc / exp2 / log2 / log10 / trunc / frac / sinh / cosh / asinh / atanh /
  atan / asin / acos / erfinv / sinc / logaddexp / hypot / atan2
- 归一化：linalg_vector_norm ord=±inf（F.normalize p=inf 依赖）
- 伪量化：fake_quantize_per_tensor_affine（标量 + tensor_qparams）/
  fake_quantize_per_channel_affine（buffer 与内联常量参数）
- 混合块：Linear → ReLU6 → F.normalize(p=inf) → fake_quantize 单段全 NPU
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.aten_lowering import _REGISTRY  # noqa: E402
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


class _Fn(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *xs):
        return self.fn(*xs)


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
        assert runner.plan.segments[0].kind == "npu"
        out = runner.run(*args)
        return out, list(runner.plan.segments[0].ir_ops)
    finally:
        runner.close()


def _check(module, args, ir_must=(), rel_tol=3e-3):
    module = module.eval()
    with torch.no_grad():
        ref = module(*args)
    out, ir_ops = _run_all_npu(module, args)
    assert tuple(out.shape) == tuple(ref.shape), (out.shape, ref.shape)
    assert _cos(out, ref) >= 0.9999, (out, ref)
    scale = max(float(ref.abs().max()), 1e-6)
    assert float((out.float() - ref.float()).abs().max()) / scale <= rel_tol, (out, ref)
    for op in ir_must:
        assert op in ir_ops, (op, ir_ops)
    return out, ref, ir_ops


# ---------------------------------------------------------------------------
# 激活
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lambd", [0.5, 1.0])
def test_x59_softshrink_all_npu(lambd):
    x = torch.linspace(-3, 3, 16).reshape(2, 8)
    x[0, 0] = 0.0
    x[0, 1] = lambd
    x[0, 2] = -lambd
    _check(_Fn(lambda t: F.softshrink(t, lambd)), (x.contiguous(),), ir_must=("Relu",))


@pytest.mark.parametrize("lambd", [0.5, 0.25])
def test_x59_hardshrink_all_npu(lambd):
    x = torch.tensor([
        [-2.0, -lambd - 0.5, -lambd, 0.0, lambd, lambd + 0.5, 2.0, -0.1],
        [0.7, -0.7, 0.2, -0.2, 1.5, -1.5, 0.0, 0.9],
    ])
    _check(_Fn(lambda t: F.hardshrink(t, lambd)), (x,), ir_must=("Mul",))


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_x59_celu_all_npu(alpha):
    x = torch.linspace(-4, 4, 16).reshape(2, 8)
    _check(_Fn(lambda t: F.celu(t, alpha)), (x,), ir_must=("Exp", "Relu"))


def test_x59_relu6_all_npu():
    x = torch.linspace(-3, 9, 16).reshape(2, 8)
    _check(_Fn(F.relu6), (x,), ir_must=("Clip",))


# ---------------------------------------------------------------------------
# 数学一元 / 二元
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name,fn,x",
    [
        ("erfc", torch.erfc, torch.linspace(-3, 3, 16).reshape(2, 8)),
        ("exp2", torch.exp2, torch.linspace(-3, 3, 16).reshape(2, 8)),
        ("log2", torch.log2, torch.tensor([[1e-3, 0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0],
                                           [0.2, 0.3, 0.7, 1.5, 3.0, 4.0, 8.0, 50.0]])),
        ("log10", torch.log10, torch.tensor([[1e-3, 0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0],
                                             [0.2, 0.3, 0.7, 1.5, 3.0, 4.0, 8.0, 50.0]])),
        ("trunc", torch.trunc, torch.linspace(-3, 3, 16).reshape(2, 8)),
        ("frac", torch.frac, torch.linspace(-3, 3, 16).reshape(2, 8)),
    ],
)
def test_x59_math_unary_basic_all_npu(name, fn, x):
    _check(_Fn(fn), (x.clone().contiguous(),))


def test_x59_hyperbolic_all_npu():
    xh = torch.linspace(-4, 4, 17).reshape(1, 17)
    _check(_Fn(torch.sinh), (xh,), ir_must=("Exp",))
    _check(_Fn(torch.cosh), (xh,), ir_must=("Exp",))
    xa = torch.linspace(-10, 10, 17).reshape(1, 17)
    _check(_Fn(torch.asinh), (xa,), ir_must=("Log", "Sqrt"))
    xg = torch.linspace(-0.9, 0.9, 17).reshape(1, 17)
    _check(_Fn(torch.atanh), (xg,), ir_must=("Log",))


def test_x59_atan_all_npu():
    x = torch.linspace(-20, 20, 21).reshape(3, 7)
    _check(_Fn(torch.atan), (x,), ir_must=("Sqrt", "Reciprocal"))


def test_x59_asin_acos_edges_all_npu():
    x = torch.tensor([[-1.0, -0.99, -0.5, 0.0, 0.5, 0.99, 1.0]])
    out, ref, _ = _check(_Fn(torch.asin), (x,), ir_must=("Sqrt",))
    assert float((out.float() - ref.float()).abs().max()) < 3e-3
    out, ref, _ = _check(_Fn(torch.acos), (x,), ir_must=("Sqrt",))
    assert float((out.float() - ref.float()).abs().max()) < 3e-3


def test_x59_erfinv_all_npu():
    x = torch.tensor([[-0.99, -0.9, -0.5, -0.1, 0.0, 0.1, 0.5, 0.9, 0.99]])
    _check(_Fn(torch.erfinv), (x,), ir_must=("Erf", "Exp"))


def test_x59_sinc_zero_and_small_all_npu():
    x = torch.tensor([[0.0, 1e-5, -1e-5, 5e-5, 1e-4, 2e-4, 0.5, -0.5,
                       1.0, 2.5, -3.3, 5.0]])
    _check(_Fn(torch.sinc), (x,), ir_must=("Floor", "Div"))


def test_x59_logaddexp_same_and_broadcast_all_npu():
    torch.manual_seed(0)
    a = torch.randn(2, 8)
    b = torch.randn(2, 8)
    _check(_Fn(torch.logaddexp), (a, b), ir_must=("Max", "Exp", "Log"))
    row = torch.randn(1, 8)
    _check(_Fn(torch.logaddexp), (a, row), ir_must=("Max", "Log"))


def test_x59_hypot_all_npu():
    a = torch.tensor([[3.0, -3.0, 0.0, 0.0, 5.0, -1e-4, 30.0, -12.0]])
    b = torch.tensor([[4.0, 4.0, 0.0, 2.0, 12.0, 2e-4, 40.0, 5.0]])
    _check(_Fn(torch.hypot), (a, b), ir_must=("Sqrt", "Max", "Min"))


def test_x59_atan2_quadrants_and_axes_all_npu():
    y = torch.tensor([[0.0, 1.0, -1.0, 0.0, 0.0, 3.0, -3.0, -3.0, 3.0, 1.0]])
    x = torch.tensor([[0.0, 0.0, 0.0, 1.0, -1.0, 4.0, 4.0, -4.0, -4.0, -2.0]])
    _check(_Fn(torch.atan2), (y, x), ir_must=("Sqrt", "Reciprocal"))


# ---------------------------------------------------------------------------
# 归一化：ord=±inf
# ---------------------------------------------------------------------------

def test_x59_vector_norm_inf_variants_all_npu():
    torch.manual_seed(1)
    z = torch.randn(2, 3, 4)
    _check(_Fn(lambda t: torch.linalg.vector_norm(t, ord=float("inf"), dim=1, keepdim=True)),
           (z,), ir_must=("ReduceMax", "Abs"))
    _check(_Fn(lambda t: torch.linalg.vector_norm(t, ord=float("inf"), dim=1, keepdim=False)),
           (z,), ir_must=("ReduceMax",))
    _check(_Fn(lambda t: torch.linalg.vector_norm(t, ord=float("-inf"), dim=1)),
           (z,), ir_must=("ReduceMin",))
    _check(_Fn(lambda t: torch.linalg.vector_norm(t, ord=float("inf"), dim=(1, 2), keepdim=True)),
           (z,), ir_must=("ReduceMax",))
    _check(_Fn(lambda t: F.normalize(t, p=float("inf"), dim=1)),
           (z,), ir_must=("ReduceMax",))


def test_x59_f_normalize_pinf_all_npu():
    torch.manual_seed(2)
    z = torch.randn(2, 5, 4)
    out, ref, ir_ops = _check(
        _Fn(lambda t: F.normalize(t, p=float("inf"), dim=1)),
        (z,), ir_must=("ReduceMax",),
    )
    # 每列最大值归一后应为 1
    assert torch.allclose(out.abs().amax(dim=1), torch.ones(2, 4), atol=5e-3), out


# ---------------------------------------------------------------------------
# 伪量化 fake_quantize（QAT）
# ---------------------------------------------------------------------------

class _FQTensor(nn.Module):
    def __init__(self, scale=0.05, zp=3, qmin=-128, qmax=127):
        super().__init__()
        self.scale, self.zp, self.qmin, self.qmax = scale, zp, qmin, qmax

    def forward(self, x):
        return torch.fake_quantize_per_tensor_affine(
            x, self.scale, self.zp, self.qmin, self.qmax)


class _FQTensorQParams(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor([0.05]))
        self.register_buffer("zp", torch.tensor([3], dtype=torch.int32))

    def forward(self, x):
        return torch.fake_quantize_per_tensor_affine(x, self.scale, self.zp, -128, 127)


class _FQChannel(nn.Module):
    def __init__(self, axis=1, channels=3):
        super().__init__()
        if axis == -1 and channels == 4:
            scales = torch.tensor([0.05, 0.1, 0.2, 0.4])
            zps = torch.tensor([0, 1, -2, 3], dtype=torch.int32)
        else:
            scales = torch.tensor([0.05, 0.1, 0.2])
            zps = torch.tensor([0, 1, -2], dtype=torch.int32)
        self.register_buffer("scales", scales)
        self.register_buffer("zps", zps)
        self.axis = axis

    def forward(self, x):
        return torch.fake_quantize_per_channel_affine(
            x, self.scales, self.zps, self.axis, -128, 127)


class _FQChannelConst(nn.Module):
    def forward(self, x):
        return torch.fake_quantize_per_channel_affine(
            x, torch.tensor([0.05, 0.1, 0.2]), torch.tensor([0, 1, -2], dtype=torch.int32),
            1, -128, 127)


def test_x59_fake_quant_per_tensor_all_npu():
    x = torch.linspace(-2.5, 2.5, 20).reshape(2, 10)
    _check(_FQTensor(), (x,), ir_must=("Round", "Clip", "Div", "Mul"))
    _check(_FQTensorQParams(), (x,), ir_must=("Round", "Clip"))


def test_x59_fake_quant_per_tensor_ties_clip_all_npu():
    # 0.025/0.05=0.5 等 tie 走 nearest-even；±10 被量化范围截断
    x = torch.tensor([[0.0, 0.125, 0.025, -0.125, 0.25, -0.25, 10.0, -10.0]])
    out, ref, _ = _check(
        _FQTensor(scale=0.05, zp=0, qmin=-128, qmax=127), (x,),
        ir_must=("Round", "Clip"),
    )
    assert float((out.float() - ref.float()).abs().max()) < 5e-3
    # 截断后的量化值落在 [qmin, qmax] 对应的浮点范围
    assert float(out.abs().max()) <= 6.4


def test_x59_fake_quant_per_channel_all_npu():
    torch.manual_seed(3)
    x = torch.randn(2, 3, 4)
    _check(_FQChannel(axis=1), (x,), ir_must=("Round", "Clip", "Div", "Mul"))
    _check(_FQChannelConst(), (x,), ir_must=("Round", "Clip"))
    y = torch.randn(2, 4, 3)
    _check(_FQChannel(axis=2), (y,), ir_must=("Round", "Clip"))


class _QATBlock(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.fc = nn.Linear(in_f, out_f, bias=True)
        self.register_buffer("scale", torch.tensor([0.02]))
        self.register_buffer("zp", torch.tensor([0], dtype=torch.int32))

    def forward(self, x):
        h = self.fc(x)
        h = F.relu6(h)
        h = F.normalize(h, p=float("inf"), dim=-1)
        return torch.fake_quantize_per_tensor_affine(h, self.scale, self.zp, -128, 127)


def test_x59_qat_block_end_to_end_all_npu():
    torch.manual_seed(4)
    m = _QATBlock(6, 4)
    x = torch.randn(3, 6)
    out, _, ir_ops = _check(
        m, (x,),
        ir_must=("Gemm", "Clip", "ReduceMax", "Round"),
        rel_tol=5e-3,
    )
    assert tuple(out.shape) == (3, 4)


def test_x59_registry_keys_registered():
    for key in (
        "softshrink.default", "hardshrink.default", "celu.default", "relu6.default",
        "erfc.default", "exp2.default", "log2.default", "log10.default",
        "trunc.default", "frac.default", "sinh.default", "cosh.default",
        "asinh.default", "atanh.default", "atan.default", "asin.default",
        "acos.default", "erfinv.default", "sinc.default", "logaddexp.default",
        "hypot.default", "atan2.default",
        "fake_quantize_per_tensor_affine.default",
        "fake_quantize_per_tensor_affine.tensor_qparams",
        "fake_quantize_per_channel_affine.default",
    ):
        assert key in _REGISTRY, key