"""X57：非零/唯一/动态输出形态的静态化与回退诊断。

覆盖：
- histc 显式 min/max 全 NPU（分箱号 + one-hot + ReduceSum）；
- repeat_interleave 的编译期常量 repeats（字面量 lifted 常量 / buffer / 标量张量 /
  dim=None / output_size）推导静态输出 shape 并展开为 Gather；
- nonzero / masked_select / unique / bincount / 运行时 repeats 的
  `dynamic_output_shape` 显式回退诊断（plan.dynamic_output_fallbacks、describe、
  summary 可见）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.torch_export import (  # noqa: E402
    TorchExportRunner,
    partition_exported,
)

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


class _Fn(torch.nn.Module):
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
        assert not runner.plan.dynamic_output_fallbacks, runner.plan.dynamic_output_fallbacks
        assert not runner.compile_errors, {
            k: v.splitlines()[0] for k, v in runner.compile_errors.items()
        }
        assert len(runner.plan.segments) == 1, [s.kind for s in runner.plan.segments]
        out = runner.run(*args)
        return out, list(runner.plan.segments[0].ir_ops)
    finally:
        runner.close()


def _check(module, args, ir_must=(), exact=False):
    module = module.eval()
    with torch.no_grad():
        ref = module(*args)
    out, ir_ops = _run_all_npu(module, args)
    assert tuple(out.shape) == tuple(ref.shape), (out.shape, ref.shape)
    if exact:
        assert torch.equal(out.float(), ref.float()), (out, ref)
    else:
        assert _cos(out, ref) >= 0.9999
        scale = max(float(ref.abs().max()), 1e-6)
        assert float((out.float() - ref.float()).abs().max()) / scale <= 3e-3
    for op in ir_must:
        assert op in ir_ops, (op, ir_ops)
    return out, ref, ir_ops


@pytest.mark.parametrize(
    "bins,lo,hi,vals",
    [
        (4, 0.0, 2.0, [[0.25, 0.75, 1.25, 1.75], [0.125, 0.375, 1.625, 1.875]]),
        (8, 0.0, 7.0, [[0.0, 1.0, 7.0, 3.0], [2.0, 7.0, 0.0, 5.0]]),  # Aria MoE 每专家 token 数形态
        (4, 0.0, 2.0, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, -0.5, 0.25, 1.75]),
        (1, -1.0, 1.0, [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]),
    ],
)
def test_x57_histc_explicit_range_all_npu(bins, lo, hi, vals):
    x = torch.tensor(vals, dtype=torch.float32)
    mod = _Fn(lambda t, b=bins, mn=lo, mx=hi: torch.histc(t, bins=b, min=mn, max=mx))
    out, _ref, _ops = _check(mod, (x,), ir_must=("Floor", "ReduceSum"), exact=True)
    assert float(out.sum()) == float(torch.histc(x, bins=bins, min=lo, max=hi).sum())


def test_x57_histc_moe_topk_router_chain_all_npu():
    """Aria 风格链路：topk indices → flatten → float32 → histc，整段全 NPU。"""
    class MoEHist(torch.nn.Module):
        def forward(self, logits):
            idx = torch.topk(logits, k=2, dim=-1).indices
            return torch.histc(idx.flatten().to(torch.float32), bins=4, min=0.0, max=3.0)

    logits = torch.tensor(
        [[0.1, 0.9, 0.2, 0.4], [0.8, 0.3, 0.6, 0.2], [0.5, 0.1, 0.7, 0.9]],
        dtype=torch.float32,
    )
    out, _ref, ir_ops = _check(MoEHist(), (logits,), ir_must=("TopK", "Floor", "ReduceSum"), exact=True)
    assert out.tolist() == [1.0, 1.0, 2.0, 2.0]
    assert sum("TopK" in op for op in ir_ops) >= 1


def test_x57_histc_default_range_fallback_diagnostic():
    """min=max=0 自动量程依赖运行时数据：明确回退，不误报成动态输出 shape。"""
    x = torch.tensor([0.1, 0.3, 1.0, -1.0], dtype=torch.float32)
    ep = torch.export.export(_Fn(lambda t: torch.histc(t, bins=4)).eval(), (x,))
    plan = partition_exported(ep)
    assert "histc" in plan.fallback_nodes
    why = next(
        seg.fallback_reasons[n]
        for seg in plan.segments if seg.kind == "fallback"
        for n in seg.node_names if n == "histc"
    )
    assert "unsupported_lowering" in why
    assert "min==max" in why and "自动量程" in why
    assert plan.dynamic_output_fallbacks == {}
    assert "unsupported_lowering" in plan.describe()


@pytest.mark.parametrize(
    "fn,x",
    [
        (lambda t: torch.repeat_interleave(t, torch.tensor([1, 2, 3]), dim=0),
         torch.arange(6, dtype=torch.float32).reshape(3, 2)),
        (lambda t: torch.repeat_interleave(t, torch.tensor([2, 1]), dim=1),
         torch.arange(4, dtype=torch.float32).reshape(2, 2)),
        (lambda t: torch.repeat_interleave(t, torch.tensor(2), dim=0),
         torch.arange(6, dtype=torch.float32).reshape(3, 2)),
        (lambda t: torch.repeat_interleave(t, torch.tensor([2]), dim=0),
         torch.arange(6, dtype=torch.float32).reshape(3, 2)),
        (lambda t: torch.repeat_interleave(t, torch.tensor([1, 2, 1, 1])),
         torch.arange(4, dtype=torch.float32).reshape(2, 2)),
        (lambda t: torch.repeat_interleave(t, torch.tensor([1, 2, 3]), dim=0, output_size=6),
         torch.arange(6, dtype=torch.float32).reshape(3, 2)),
    ],
)
def test_x57_repeat_interleave_const_repeats_all_npu(fn, x):
    _check(_Fn(fn), (x,), ir_must=("Gather",), exact=True)


def test_x57_repeat_interleave_buffer_repeats_all_npu():
    class BufRep(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("rep", torch.tensor([2, 1]))

        def forward(self, t):
            return torch.repeat_interleave(t, self.rep, dim=1)

    x = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    _check(BufRep(), (x,), ir_must=("Gather",), exact=True)


def test_x57_repeat_interleave_runtime_repeats_diagnostic():
    x = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    r = torch.tensor([1, 2, 3])
    ep = torch.export.export(
        _Fn(lambda t, rr: torch.repeat_interleave(t, rr, dim=0)).eval(), (x, r)
    )
    plan = partition_exported(ep)
    assert "repeat_interleave" in plan.fallback_nodes
    why = plan.dynamic_output_fallbacks["repeat_interleave"]
    assert why.startswith("dynamic_output_shape:")
    assert "动态输出形状不下沉" in why
    assert "repeats 是运行时张量" in why
    assert plan.runtime_index_fallbacks == {}
    assert "dynamic_output_shape" in plan.describe()


@pytest.mark.parametrize(
    "label,fn,args,must_hit",
    [
        ("nonzero", lambda x: torch.nonzero(x), (torch.tensor([[0., 1.], [2., 0.]]),), "nonzero"),
        ("masked_select",
         lambda x, m: torch.masked_select(x, m),
         (torch.randn(2, 3), torch.tensor([[True, False, True], [False, True, False]])),
         "masked_select"),
        ("unique", lambda x: torch.unique(x), (torch.tensor([3., 1., 2., 1.]),), "_unique2"),
        ("bincount", lambda x: torch.bincount(x), (torch.tensor([0, 1, 1, 3]),), "bincount"),
        ("repeat_tensor",
         lambda r: torch.repeat_interleave(r),
         (torch.tensor([1, 2, 3]),), "repeat_interleave"),
    ],
)
def test_x57_dynamic_output_fallback_diagnostics(label, fn, args, must_hit):
    ep = torch.export.export(_Fn(fn).eval(), args)
    plan = partition_exported(ep)
    assert plan.fallback_nodes, label
    assert must_hit in plan.dynamic_output_fallbacks, (label, plan.fallback_nodes, plan.dynamic_output_fallbacks)
    for why in plan.dynamic_output_fallbacks.values():
        assert why.startswith("dynamic_output_shape:")
        assert "动态输出形状不下沉" in why
    assert plan.runtime_index_fallbacks == {}
    assert "dynamic_output_shape" in plan.describe()
    fb_seg_reasons = [
        why for seg in plan.segments if seg.kind == "fallback"
        for why in seg.fallback_reasons.values()
    ]
    assert any("动态输出形状不下沉" in why for why in fb_seg_reasons)


def test_x57_unique_getitem_propagates_dynamic_diagnostic():
    x = torch.tensor([3., 1., 2., 1.])
    ep = torch.export.export(_Fn(lambda t: torch.unique(t)).eval(), (x,))
    plan = partition_exported(ep)
    assert {"_unique2", "getitem_3"} <= set(plan.fallback_nodes)
    assert {"_unique2", "getitem_3"} <= set(plan.dynamic_output_fallbacks)
    assert "getitem_3" in plan.describe()


def test_x57_repeat_tensor_static_output_size_is_not_dynamic_shape():
    r = torch.tensor([1, 2, 3])
    ep = torch.export.export(_Fn(lambda t: torch.repeat_interleave(t, output_size=6)).eval(), (r,))
    plan = partition_exported(ep)
    assert "repeat_interleave" in plan.fallback_nodes
    assert plan.dynamic_output_fallbacks == {}
    why = next(
        seg.fallback_reasons[n]
        for seg in plan.segments if seg.kind == "fallback"
        for n in seg.node_names if n == "repeat_interleave"
    )
    assert "unsupported_lowering" in why and "output_size" in why


def test_x57_dynamic_output_diagnostic_in_summary():
    """runner.summary() 透出 dynamic_output_fallbacks，回退路径数值仍对拍。"""
    backend = _require_npu()
    x = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    r = torch.tensor([1, 2, 3])
    model = _Fn(lambda t, rr: torch.repeat_interleave(t, rr, dim=0)).eval()
    args = (x, r)
    runner = TorchExportRunner.from_module(
        model, args, backend=backend, fallback_device="cpu"
    )
    try:
        runner.compile()
        out = runner.run(*args)
        with torch.no_grad():
            ref = model(*args)
        s = runner.summary()
    finally:
        runner.close()
    assert torch.equal(out, ref)
    assert "repeat_interleave" in s["dynamic_output_fallbacks"]
    assert "动态输出形状不下沉" in s["dynamic_output_fallbacks"]["repeat_interleave"]
    fb_segs = [seg for seg in s["segments"] if seg["kind"] == "fallback"]
    assert fb_segs and "repeat_interleave" in fb_segs[0]["fallback_reasons"]