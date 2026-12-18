"""X32：Qwen3-Next / Qwen3.5-MoE 的 linear_attention（GatedDeltaNet）整层全 NPU 测试。

覆盖：
- Qwen3Next / Qwen3.5-MoE 的 ``linear_attention`` 微型整层：0 回退、单段全 NPU、
  ``compile_errors`` 为空、cos ≥ 0.9999、maxabs ≤ 1e-2；
- 导出期 GatedDeltaNet ``chunk_size`` 自适应包装：按 seq_len 取不超过 64 的 2 的幂，
  且上下文退出后原实例属性还原；
- ``slice_scatter`` / ``select_scatter`` → 单条 ``ScatterNDUpdate`` lowering 的数值对拍；
- rank≥4 同形 ``Add`` 1D 展平 workaround 的数值对拍与 IR 形态。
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
    _adaptive_gated_delta_chunk,
    _is_effectful_node,
)

torch.set_num_threads(1)

CASES = ["qwen3_next_linear", "qwen3_5_moe_linear"]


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
    import importlib.util

    path = ROOT / "bench" / "x32_linear_attention.py"
    spec = importlib.util.spec_from_file_location("x32_linear_attention", path)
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
        from npux.frontend.ir_export import export_ir

        xml, _ = export_ir(seg.graph, weight_dtype="float16")
        xml_str = xml.decode() if isinstance(xml, (bytes, bytearray)) else xml
        return out, list(seg.ir_ops), xml_str
    finally:
        runner.close()


@pytest.mark.parametrize("name", CASES)
def test_x32_linear_attention_case_all_npu(name: str):
    torch.manual_seed(0)
    module, args = _build_case(name)
    with torch.no_grad():
        ref = module(*args)
    out, ir_ops, _xml = _run_all_npu(module, args)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    cos = _cos(out, ref)
    maxabs = float((out.float() - ref.float()).abs().max())
    scale = max(float(ref.abs().max()), 1e-6)
    assert cos >= 0.9999, (name, cos)
    assert maxabs <= 1e-2 or maxabs / scale <= 1e-2, (name, maxabs, scale)
    assert "ScatterND" in ir_ops, name


def test_adaptive_gated_delta_chunk_picks_and_restores():
    seen = []

    def fake_rule(*args, chunk_size=None, **kwargs):
        seen.append(chunk_size)
        return chunk_size

    class FakeGatedDeltaNet(torch.nn.Module):
        head_k_dim = 16
        head_v_dim = 16

        def __init__(self):
            super().__init__()
            self.chunk_gated_delta_rule = fake_rule

    m = FakeGatedDeltaNet()
    assert m.chunk_gated_delta_rule is fake_rule
    with _adaptive_gated_delta_chunk(m):
        wrapped = m.chunk_gated_delta_rule
        assert wrapped is not fake_rule
        for seq, expect in [(1, 1), (8, 8), (17, 32), (64, 64), (128, 64)]:
            q = torch.zeros(1, seq, 2, 16)
            assert m.chunk_gated_delta_rule(q) == expect, seq
        # 显式传入 chunk_size 时保持不变
        assert m.chunk_gated_delta_rule(torch.zeros(1, 8, 2, 16), chunk_size=4) == 4
    assert m.chunk_gated_delta_rule is fake_rule
    assert seen and seen[0] == 1


def test_effectful_node_predicate_excludes_magic_methods():
    class FakeNode:
        def __init__(self, target):
            self.op = "call_function"
            self.target = target

    assert _is_effectful_node(FakeNode("aten.copy_.default"))
    assert _is_effectful_node(FakeNode("aten.fill_.Scalar"))
    assert not _is_effectful_node(FakeNode("aten.__and__.Tensor"))
    assert not _is_effectful_node(FakeNode("aten.new_ones.default"))
    assert not _is_effectful_node(FakeNode("aten.slice_scatter.default"))


class _ScatterSliceSelect(torch.nn.Module):
    def forward(self, x, v):
        z = torch.slice_scatter(x, v, dim=3, start=2, end=5)
        return torch.select_scatter(z, z[..., 6, :], dim=3, index=1)


def test_scatternd_slice_select_all_npu():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 1, 8, 8)
    v = torch.randn(1, 2, 1, 3, 8)
    mod = _ScatterSliceSelect().eval()
    with torch.no_grad():
        ref = mod(x, v)
    out, ir_ops, _xml = _run_all_npu(mod, (x, v))
    assert out.shape == ref.shape
    assert ir_ops.count("ScatterND") == 2, ir_ops
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3


class _Rank4AddFromSlices(torch.nn.Module):
    def forward(self, x, y):
        return x[:, :, :, :2] + y[:, :, :, :2]


def test_rank4_same_shape_add_flatten_workaround():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 1, 4)
    y = torch.randn(1, 2, 1, 4)
    mod = _Rank4AddFromSlices().eval()
    with torch.no_grad():
        ref = mod(x, y)
    out, ir_ops, xml = _run_all_npu(mod, (x, y))
    assert out.shape == ref.shape == (1, 2, 1, 2)
    # 展平 workaround：同形 rank≥4 Add 在 IR 层出现 flat 展平 Reshape 中间层
    assert "Add" in ir_ops, ir_ops
    assert "_flat" in xml or "/flat" in xml, xml[:300]
    assert float((out.float() - ref.float()).abs().max()) <= 2e-3