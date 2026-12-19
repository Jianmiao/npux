"""X55：索引/scatter 长尾算子（scatter_reduce / index_fill / index_copy / take
+ 大 K index_add、多索引 trailing 广播、大 N masked_scatter、>64 scatter_add）。

全部用例要求：单段全 NPU、0 回退、compile_errors 为空、cos ≥ 0.9999、
相对误差 ≤ 3e-3。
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


def _check(module, args, ir_must=()):
    module = module.eval()
    with torch.no_grad():
        ref = module(*args)
    out, ir_ops = _run_all_npu(module, args)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert _cos(out, ref) >= 0.9999
    scale = max(float(ref.abs().max()), 1e-6)
    assert float((out.float() - ref.float()).abs().max()) / scale <= 3e-3, (
        float((out.float() - ref.float()).abs().max()), scale)
    for op in ir_must:
        assert op in ir_ops, (op, ir_ops)
    return out, ref, ir_ops


# ---------------------------------------------------------------------------
# index_add 大 K（MoE token 数可能上百）+ index_put 多索引 trailing 广播
# ---------------------------------------------------------------------------

class _IndexAddLargeK(torch.nn.Module):
    def forward(self, x, idx, src):
        return x.index_add(0, idx, src, alpha=1.5)


def test_x55_index_add_large_k_all_npu():
    torch.manual_seed(0)
    x = torch.randn(6, 4) * 0.5
    k = 128
    idx = torch.randint(0, 6, (k,), dtype=torch.long)
    src = torch.randn(k, 4) * 0.5
    _check(_IndexAddLargeK(), (x, idx, src), ir_must=("MatMul", "Add"))


class _IndexPutMultiTrailing(torch.nn.Module):
    def __init__(self, accumulate):
        super().__init__()
        self.accumulate = accumulate

    def forward(self, x, r, c, values):
        return x.index_put((r, c), values, accumulate=self.accumulate)


@pytest.mark.parametrize(
    "accumulate,values",
    [
        (False, [[1.5, -0.5, 2.0], [0.25, 0.75, -1.0]]),
        (True, [[0.5], [-0.75]]),
    ],
)
def test_x55_index_put_multi_trailing_broadcast_all_npu(accumulate, values):
    torch.manual_seed(0)
    x = torch.randn(4, 5, 3) * 0.5
    r = torch.tensor([0, 2], dtype=torch.long)
    c = torch.tensor([1, 4], dtype=torch.long)
    v = torch.tensor(values, dtype=torch.float32)
    _check(_IndexPutMultiTrailing(accumulate), (x, r, c, v),
           ir_must=("Mul", "Add"))


class _IndexPut3IdxTrailing(torch.nn.Module):
    def forward(self, x, a, b, c, values):
        return x.index_put((a, b, c), values)


def test_x55_index_put_3idx_trailing_broadcast_all_npu():
    torch.manual_seed(0)
    x = torch.randn(3, 4, 5, 2) * 0.5
    a = torch.tensor([0, 2], dtype=torch.long)
    b = torch.tensor([1, 3], dtype=torch.long)
    c = torch.tensor([4, 0], dtype=torch.long)
    v = torch.tensor([[1.25], [-2.5]], dtype=torch.float32)  # [K, 1] -> 尾维 2 广播
    _check(_IndexPut3IdxTrailing(), (x, a, b, c, v), ir_must=("Mul", "Add"))


# ---------------------------------------------------------------------------
# masked_scatter 大 N 分块（>1024）
# ---------------------------------------------------------------------------

class _MaskedScatterLarge(torch.nn.Module):
    def forward(self, x, src):
        mask = x > 0
        return torch.masked_scatter(x, mask, src)


def test_x55_masked_scatter_large_n_all_npu():
    torch.manual_seed(0)
    x = torch.randn(2, 600) * 0.5
    n_pos = int((x > 0).sum())
    assert n_pos > 0
    src = torch.arange(1, n_pos + 1, dtype=torch.float32) * 0.25
    _check(_MaskedScatterLarge(), (x, src), ir_must=("Gather", "MatMul", "MatMul"))


# ---------------------------------------------------------------------------
# scatter_add 源维 >64 分块
# ---------------------------------------------------------------------------

class _ScatterAddLarge(torch.nn.Module):
    def forward(self, x, idx, src):
        return x.scatter_add(1, idx, src)


def test_x55_scatter_add_source_gt64_all_npu():
    torch.manual_seed(0)
    x = torch.randn(2, 8) * 0.5
    s = 72
    idx = torch.randint(0, 8, (2, s), dtype=torch.long)
    # 每行至少留一个未命中目标列，验证累加与保底
    idx[0, 0] = 0
    src = torch.randn(2, s) * 0.25
    _check(_ScatterAddLarge(), (x, idx, src), ir_must=("Mul", "Add"))


# ---------------------------------------------------------------------------
# scatter_reduce：sum / mean / amax / amin / prod × include_self
# ---------------------------------------------------------------------------

class _ScatterReduce(torch.nn.Module):
    def __init__(self, dim, reduce, include_self):
        super().__init__()
        self.dim = dim
        self.reduce = reduce
        self.include_self = include_self

    def forward(self, x, idx, src):
        return x.scatter_reduce(
            self.dim, idx, src, self.reduce, include_self=self.include_self)


_REDUCE_IR = {
    "sum": ("Mul", "Add"),
    "mean": ("Div", "Add"),
    "amax": ("Max",),
    "amin": ("Min",),
    "prod": ("Mul",),
}


@pytest.mark.parametrize("reduce", ["sum", "mean", "amax", "amin", "prod"])
@pytest.mark.parametrize("include_self", [True, False])
def test_x55_scatter_reduce_all_npu(reduce, include_self):
    torch.manual_seed(0)
    x = torch.randn(2, 5) * 0.5
    idx = torch.tensor([[0, 0, 3, 3], [1, 1, 1, 4]], dtype=torch.long)
    if reduce == "prod":
        x = (x.abs() * 0.3 + 0.8)
        src = torch.rand(2, 4) * 0.4 + 0.7
    else:
        src = torch.randn(2, 4) * 0.5
    _check(_ScatterReduce(1, reduce, include_self), (x, idx, src),
           ir_must=_REDUCE_IR[reduce])


def test_x55_scatter_reduce_dim0_all_npu():
    torch.manual_seed(0)
    x = torch.randn(5, 3) * 0.5
    idx = torch.tensor([[0, 2, 2], [1, 0, 2]], dtype=torch.long)
    src = torch.randn(2, 3) * 0.5
    _check(_ScatterReduce(0, "sum", False), (x, idx, src),
           ir_must=("Mul", "Add"))


# ---------------------------------------------------------------------------
# index_fill / index_copy / take
# ---------------------------------------------------------------------------

class _IndexFillScalar(torch.nn.Module):
    def forward(self, x, idx):
        return x.index_fill(1, idx, -2.0)


class _IndexFillTensor(torch.nn.Module):
    def forward(self, x, idx, value):
        return x.index_fill(0, idx, value)


def test_x55_index_fill_scalar_all_npu():
    torch.manual_seed(0)
    x = torch.randn(3, 5) * 0.5
    idx = torch.tensor([1, 4, 1], dtype=torch.long)
    _check(_IndexFillScalar(), (x, idx), ir_must=("MatMul", "Clip"))


def test_x55_index_fill_tensor_value_all_npu():
    torch.manual_seed(0)
    x = torch.randn(4, 3) * 0.5
    idx = torch.tensor([2, 0, 2], dtype=torch.long)
    val = torch.tensor(1.75, dtype=torch.float32)
    _check(_IndexFillTensor(), (x, idx, val), ir_must=("MatMul", "Clip"))


class _IndexCopy(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, idx, src):
        return x.index_copy(self.dim, idx, src)


@pytest.mark.parametrize(
    "dim,shape,idx,srows",
    [
        (0, (4, 3), [2, 0], 2),
        (1, (2, 4), [3, 1, 0], 3),
        (2, (2, 3, 4), [1, 3], 2),
    ],
)
def test_x55_index_copy_all_npu(dim, shape, idx, srows):
    torch.manual_seed(0)
    x = torch.randn(*shape) * 0.5
    src_shape = list(shape)
    src_shape[dim] = srows
    src = torch.randn(*src_shape) * 0.5
    i = torch.tensor(idx, dtype=torch.long)
    _check(_IndexCopy(dim), (x, i, src), ir_must=("Mul", "Add"))


class _Take(torch.nn.Module):
    def forward(self, x, idx):
        return torch.take(x, idx)


def test_x55_take_all_npu():
    torch.manual_seed(0)
    x = torch.randn(3, 4) * 0.5
    # 含负索引（-1 -> 11，-6 -> 6）与多维 index
    idx = torch.tensor([[0, -1, 5], [11, 4, -6]], dtype=torch.long)
    _check(_Take(), (x, idx), ir_must=("Gather",))