"""X53：长尾索引/scatter 算子（index_add / scatter_add / index_put / masked_scatter）全 NPU 对拍。"""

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


class _IndexAdd(torch.nn.Module):
    def __init__(self, dim, alpha=1.0):
        super().__init__()
        self.dim = dim
        self.alpha = alpha

    def forward(self, x, idx, src):
        return x.index_add(self.dim, idx, src, alpha=self.alpha)


class _ScatterAdd(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, idx, src):
        return x.scatter_add(self.dim, idx, src)


class _IndexPut(torch.nn.Module):
    def __init__(self, accumulate=False):
        super().__init__()
        self.accumulate = accumulate

    def forward(self, x, idx, values):
        return x.index_put((idx,), values, accumulate=self.accumulate)


class _IndexPut2D(torch.nn.Module):
    def __init__(self, accumulate=False):
        super().__init__()
        self.accumulate = accumulate

    def forward(self, x, r, c, values):
        return x.index_put((r, c), values, accumulate=self.accumulate)


class _MaskedScatter(torch.nn.Module):
    def forward(self, x, src):
        mask = x > 0
        return torch.masked_scatter(x, mask, src)


class _IndexAddScatterChain(torch.nn.Module):
    """简化 MoE 路由：index_add 聚合 + scatter_add 统计。"""

    def forward(self, x, idx, src, eidx, evals):
        h = x.index_add(0, idx, src, alpha=self_alpha())
        return h.scatter_add(0, eidx, evals)


def self_alpha():
    return 1.0


@pytest.mark.parametrize(
    "dim,shape,idx,src_shape,alpha",
    [
        (0, (4, 3), [0, 2, 0, 3, 0], (5, 3), 1.0),
        (1, (2, 5), [0, 3, 1, 3], (2, 4), 1.0),
        (1, (2, 4, 3), [2, 0, 2], (2, 3, 3), 1.0),
        (0, (8, 4), [0, 7, 1, 7, 3, 0, 5, 2, 2, 6, 4, 7, 1, 0, 3, 5], (16, 4), 2.0),
    ],
)
def test_x53_index_add_all_npu(dim, shape, idx, src_shape, alpha):
    torch.manual_seed(0)
    mod = _IndexAdd(dim, alpha)
    x = torch.randn(*shape) * 0.5
    s = torch.randn(*src_shape) * 0.5
    i = torch.tensor(idx, dtype=torch.long)
    _check(mod, (x, i, s), ir_must=("MatMul", "Add"))


@pytest.mark.parametrize(
    "dim,shape,idx_shape,idx",
    [
        (0, (4, 3), (2, 3), [[0, 1, 0], [2, 0, 1]]),
        (1, (2, 4), (2, 3), [[0, 2, 0], [3, 1, 3]]),
        (2, (2, 3, 4), (2, 3, 2), [[[0, 2], [1, 1], [3, 0]],
                                    [[2, 2], [0, 3], [1, 1]]]),
    ],
)
def test_x53_scatter_add_all_npu(dim, shape, idx_shape, idx):
    torch.manual_seed(0)
    mod = _ScatterAdd(dim)
    x = torch.randn(*shape) * 0.5
    i = torch.tensor(idx, dtype=torch.long)
    s = torch.randn(*idx_shape) * 0.5
    _check(mod, (x, i, s), ir_must=("Mul", "Add"))


@pytest.mark.parametrize(
    "accumulate,shape,idx,vals",
    [
        (False, (4, 3), [0, 2, 0], [[1.5, -0.5, 2.0], [0.25, 0.75, -1.0], [3.0, 2.0, 1.0]]),
        (True, (4, 3), [0, 2, 0], [[1.5, -0.5, 2.0], [0.25, 0.75, -1.0], [3.0, 2.0, 1.0]]),
        (False, (4, 3), [1, 3], [[2.0, -3.0, 0.5], [-1.0, 0.25, 3.0]]),
        (False, (4, 3), [2, 0], [[1.0], [-2.0]]),
    ],
)
def test_x53_index_put_single_all_npu(accumulate, shape, idx, vals):
    torch.manual_seed(0)
    mod = _IndexPut(accumulate)
    x = torch.randn(*shape) * 0.5
    i = torch.tensor(idx, dtype=torch.long)
    v = torch.tensor(vals, dtype=torch.float32)
    _check(mod, (x, i, v), ir_must=("Mul", "Add"))


@pytest.mark.parametrize(
    "accumulate,rows,cols,vals",
    [
        (False, [0, 2, 1], [1, 3, 0], [1.5, -2.0, 0.75]),
        (True, [0, 1, 0], [2, 0, 2], [1.5, 2.5, 3.5]),
    ],
)
def test_x53_index_put_2d_all_npu(accumulate, rows, cols, vals):
    torch.manual_seed(0)
    mod = _IndexPut2D(accumulate)
    x = torch.randn(4, 5) * 0.5
    r = torch.tensor(rows, dtype=torch.long)
    c = torch.tensor(cols, dtype=torch.long)
    v = torch.tensor(vals, dtype=torch.float32)
    _check(mod, (x, r, c, v), ir_must=("Mul", "Add"))


def test_x53_masked_scatter_all_npu():
    torch.manual_seed(0)
    mod = _MaskedScatter()
    x = torch.tensor(
        [[0.5, -0.25, 1.0, -1.5],
         [2.0, -0.5, 0.75, 0.25],
         [-2.0, 1.25, -0.75, 3.0]], dtype=torch.float32)
    n_pos = int((x > 0).sum())
    src = torch.arange(1, n_pos + 1, dtype=torch.float32) * 0.3
    _check(mod, (x, src), ir_must=("Gather", "MatMul"))


def test_x53_index_add_scatter_chain_all_npu():
    torch.manual_seed(0)
    mod = _IndexAddScatterChain()
    x = torch.randn(4, 3) * 0.5
    idx = torch.tensor([0, 2, 0, 3, 1], dtype=torch.long)
    src = torch.randn(5, 3) * 0.5
    eidx = torch.tensor([[0, 1, 0], [2, 0, 3]], dtype=torch.long)
    evals = torch.randn(2, 3) * 0.5
    _check(mod, (x, idx, src, eidx, evals), ir_must=("MatMul", "Add"))