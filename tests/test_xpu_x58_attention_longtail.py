"""X58：注意力 / Transformer 长尾。

覆盖：
- SDPA 真 GQA（enable_gqa=True 且 kv head 数整除 q head 数）→ Gather 重复 k/v 头；
- SDPA 导出变体：3D (B,L,E) + attn_mask（含 bool 位置掩码）、矩形 causal、flash CPU 变体；
- einsum ``...`` 省略号（attention / RoPE 常见写法）与省略号广播；
- embedding_bag（sum / mean / max、padding_idx、空袋、include_last_offset、
  per_sample_weights、常量 offsets 内联）。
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
from npux.frontend.torch_export import TorchExportRunner, partition_exported  # noqa: E402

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


def _check(module, args, ir_must=(), rel_tol=3e-3, exact=False):
    module = module.eval()
    with torch.no_grad():
        ref = module(*args)
    out, ir_ops = _run_all_npu(module, args)
    assert tuple(out.shape) == tuple(ref.shape), (out.shape, ref.shape)
    if exact:
        assert torch.equal(out.float(), ref.float()), (out, ref)
    else:
        assert _cos(out, ref) >= 0.9999, (out, ref)
        scale = max(float(ref.abs().max()), 1e-6)
        assert float((out.float() - ref.float()).abs().max()) / scale <= rel_tol
    for op in ir_must:
        assert op in ir_ops, (op, ir_ops)
    return out, ref, ir_ops


# ---------------------------------------------------------------------------
# SDPA：GQA / 3D mask / 矩形 causal / flash CPU 变体
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "q_shape,kv_shape",
    [
        ((1, 4, 3, 8), (1, 2, 5, 8)),    # GQA 2 倍
        ((2, 8, 4, 16), (2, 2, 6, 16)),  # GQA 4 倍
        ((1, 6, 4, 8), (1, 3, 5, 8)),    # GQA 2 倍（3 kv 头）
    ],
)
def test_x58_sdpa_gqa_all_npu(q_shape, kv_shape):
    torch.manual_seed(0)
    q = torch.randn(*q_shape)
    k = torch.randn(*kv_shape)
    v = torch.randn(*kv_shape)
    mod = _Fn(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, enable_gqa=True))
    _check(mod, (q, k, v), ir_must=("Gather", "MatMul", "Softmax"))


def test_x58_sdpa_gqa_mask_scale_all_npu():
    torch.manual_seed(1)
    q = torch.randn(2, 6, 4, 8)
    k = torch.randn(2, 3, 5, 8)
    v = torch.randn(2, 3, 5, 8)
    mask = torch.randn(4, 5) * 0.5
    mod = _Fn(lambda q, k, v, m: F.scaled_dot_product_attention(
        q, k, v, attn_mask=m, scale=0.3, enable_gqa=True))
    _check(mod, (q, k, v, mask), ir_must=("Gather", "Softmax"))


def test_x58_sdpa_single_kv_head_broadcast_all_npu():
    """Falcon MQA/ALiBi：q 4 头、kv 1 头且不传 enable_gqa，走 MatMul 广播。"""
    torch.manual_seed(8)
    q = torch.randn(1, 4, 3, 8)
    k = torch.randn(1, 1, 5, 8)
    v = torch.randn(1, 1, 5, 8)
    mod = _Fn(lambda q, k, v: F.scaled_dot_product_attention(q, k, v))
    _check(mod, (q, k, v), ir_must=("MatMul", "Softmax"))


@pytest.mark.parametrize("lq,ls", [(3, 5), (5, 3), (4, 4)])
def test_x58_sdpa_rectangular_causal_all_npu(lq, ls):
    torch.manual_seed(2)
    q = torch.randn(1, 2, lq, 8)
    k = torch.randn(1, 2, ls, 8)
    v = torch.randn(1, 2, ls, 8)
    mod = _Fn(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True))
    _check(mod, (q, k, v), ir_must=("Softmax", "MatMul"))


def test_x58_sdpa_3d_float_mask_all_npu():
    torch.manual_seed(3)
    q = torch.randn(1, 4, 8)
    k = torch.randn(1, 4, 8)
    v = torch.randn(1, 4, 8)
    mask = torch.randn(4, 4)
    mod = _Fn(lambda q, k, v, m: F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=0.25))
    _check(mod, (q, k, v, mask), ir_must=("Squeeze", "Softmax"))


def test_x58_sdpa_3d_bls_mask_all_npu():
    torch.manual_seed(4)
    q = torch.randn(2, 3, 8)
    k = torch.randn(2, 4, 8)
    v = torch.randn(2, 4, 8)
    mask = torch.randn(2, 3, 4)
    mod = _Fn(lambda q, k, v, m: F.scaled_dot_product_attention(q, k, v, attn_mask=m))
    _check(mod, (q, k, v, mask), ir_must=("Squeeze", "Softmax"))


def test_x58_sdpa_3d_bool_position_mask_all_npu():
    class _M3Bool(nn.Module):
        def forward(self, q, k, v):
            seq = q.shape[-2]
            pos = torch.arange(seq, dtype=torch.float32)
            mask = pos[:, None] >= pos[None, :]
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    torch.manual_seed(5)
    q = torch.randn(1, 5, 8)
    k = torch.randn(1, 5, 8)
    v = torch.randn(1, 5, 8)
    _check(_M3Bool(), (q, k, v), ir_must=("Squeeze", "Softmax", "Mul"))


def test_x58_flash_attention_cpu_variant_causal_all_npu():
    class _FlashCausal(nn.Module):
        def forward(self, q, k, v):
            out, _lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default(
                q, k, v, 0.0, True)
            return out

    torch.manual_seed(6)
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    _check(_FlashCausal(), (q, k, v), ir_must=("Softmax", "MatMul"))


def test_x58_flash_attention_cpu_variant_mask_scale_all_npu():
    class _FlashMask(nn.Module):
        def forward(self, q, k, v, m):
            return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default(
                q, k, v, 0.0, False, attn_mask=m, scale=0.4)[0]

    torch.manual_seed(7)
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    mask = torch.randn(4, 4) * 0.5
    _check(_FlashMask(), (q, k, v, mask), ir_must=("Softmax", "MatMul"))


class _MiniGQA(nn.Module):
    """微型 GQA Transformer 自注意力块：投影 → reshape/transpose → GQA SDPA → 输出投影。"""

    def __init__(self):
        super().__init__()
        torch.manual_seed(9)
        self.wq = nn.Parameter(torch.randn(32, 32) * 0.2)
        self.wk = nn.Parameter(torch.randn(32, 16) * 0.2)
        self.wv = nn.Parameter(torch.randn(32, 16) * 0.2)
        self.wo = nn.Parameter(torch.randn(32, 32) * 0.2)

    def forward(self, x, mask):
        q = (x @ self.wq).reshape(1, 5, 4, 8).transpose(1, 2)
        k = (x @ self.wk).reshape(1, 5, 2, 8).transpose(1, 2)
        v = (x @ self.wv).reshape(1, 5, 2, 8).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        o = o.transpose(1, 2).reshape(1, 5, 32)
        return o @ self.wo


def test_x58_mini_gqa_attention_block_all_npu():
    x = torch.randn(1, 5, 32)
    mask = torch.triu(torch.full((5, 5), -1.0e4), diagonal=1)
    _check(_MiniGQA(), (x, mask), ir_must=("Gather", "MatMul", "Softmax"))


# ---------------------------------------------------------------------------
# einsum：省略号 / 省略号广播
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "eq,shape_a,shape_b",
    [
        ("...qc,...kc->...qk", (2, 4, 8), (2, 5, 8)),
        ("...hqk,...hkc->...qhc", (2, 3, 4, 8), (2, 3, 8, 5)),
        ("... i d, ... j d -> ... i j", (1, 2, 4, 8), (1, 2, 5, 8)),
        ("...ij,...jk", (1, 3, 4), (2, 4, 5)),   # 省略号广播 + 隐式输出
        ("...d,d->...d", (2, 3, 8), (8,)),       # 单边省略号
    ],
)
def test_x58_einsum_ellipsis_all_npu(eq, shape_a, shape_b):
    torch.manual_seed(8)
    a = torch.randn(*shape_a)
    b = torch.randn(*shape_b)
    mod = _Fn(lambda a, b, eq=eq: torch.einsum(eq, a, b))
    _check(mod, (a, b), ir_must=("MatMul",))


def test_x58_einsum_ellipsis_rejects_missing_output_ellipsis():
    from npux.frontend.aten_lowering import LoweringUnsupported, lower_aten

    a = torch.randn(2, 4, 8)
    b = torch.randn(2, 5, 8)
    ep = torch.export.export(_Fn(lambda a, b: torch.einsum("...qc,...kc->qk", a, b)).eval(),
                             (a, b))
    node = next(n for n in ep.graph.nodes
                if n.op == "call_function" and "einsum" in str(n.target))
    # PyTorch 本身可能先报错；若导出成功，则必须明确拒绝而不是猜语义
    with pytest.raises(LoweringUnsupported):
        lower_aten(node, {})


# ---------------------------------------------------------------------------
# embedding_bag
# ---------------------------------------------------------------------------


class _EB(nn.Module):
    def __init__(self, mode="sum", padding_idx=None, include_last=False, per_sample=False):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(-5, 5, 40).reshape(10, 4))
        self.mode = mode
        self.padding_idx = padding_idx
        self.include_last = include_last
        self.per_sample = per_sample

    def forward(self, idx, off, psw=None):
        return F.embedding_bag(
            idx, self.weight, off, mode=self.mode, padding_idx=self.padding_idx,
            include_last_offset=self.include_last,
            per_sample_weights=(psw if self.per_sample else None),
        )


@pytest.mark.parametrize("mode", ["sum", "mean", "max"])
def test_x58_embedding_bag_modes_all_npu(mode):
    idx = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    off = torch.tensor([0, 2], dtype=torch.long)
    ir_must = ("Gather", "ReduceSum") + (("ReduceMax",) if mode == "max" else ())
    _check(_EB(mode=mode), (idx, off), ir_must=ir_must)


@pytest.mark.parametrize("mode", ["sum", "mean", "max"])
def test_x58_embedding_bag_empty_and_padding_all_npu(mode):
    # bag0=[0,0) 空袋；bag1=[1,0) 含 padding 只留 1 个元素；bag2=[2,4) 正常；
    # bag3=[4,4) 空袋（offsets 长度 4，不含结束哨兵）
    idx = torch.tensor([1, 0, 2, 4], dtype=torch.long)
    off = torch.tensor([0, 0, 2, 4], dtype=torch.long)
    _check(_EB(mode=mode, padding_idx=0), (idx, off), ir_must=("Gather", "ReduceSum"))


def test_x58_embedding_bag_all_padding_max_zero_all_npu():
    idx = torch.tensor([0, 0, 1], dtype=torch.long)
    off = torch.tensor([0, 0, 2], dtype=torch.long)
    out, _ref, _ops = _check(_EB(mode="max", padding_idx=0), (idx, off),
                             ir_must=("Gather", "ReduceMax"))
    assert torch.all(out[0].float() == 0.0)
    assert torch.all(out[1].float() == 0.0)


def test_x58_embedding_bag_include_last_offset_all_npu():
    idx = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    off = torch.tensor([0, 2, 2, 5], dtype=torch.long)
    _check(_EB(mode="mean", include_last=True), (idx, off), ir_must=("Gather", "ReduceSum"))


def test_x58_embedding_bag_per_sample_weights_all_npu():
    idx = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    off = torch.tensor([0, 2], dtype=torch.long)
    psw = torch.tensor([0.5, 2.0, 1.5, -0.25], dtype=torch.float32)
    _check(_EB(mode="sum", per_sample=True), (idx, off, psw),
           ir_must=("Gather", "Mul", "ReduceSum"))


def test_x58_embedding_bag_constant_offsets_inlined_all_npu():
    class _EBConst(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.linspace(-5, 5, 40).reshape(10, 4))

        def forward(self, idx):
            off = torch.tensor([0, 2, 2, 4], dtype=torch.long)
            return F.embedding_bag(idx, self.weight, off, mode="mean")

    idx = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    _check(_EBConst(), (idx,), ir_must=("Gather", "ReduceSum"))


def test_x58_embedding_bag_offsets_from_arange_all_npu():
    class _EBArange(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.linspace(-5, 5, 40).reshape(10, 4))

        def forward(self, idx):
            off = torch.arange(0, 4, 2, dtype=torch.long)
            return F.embedding_bag(idx, self.weight, off, mode="sum")

    idx = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    _check(_EBArange(), (idx,), ir_must=("Gather", "ReduceSum"))


def test_x58_flash_logsumexp_aux_output_diagnostic():
    class _FlashLse(nn.Module):
        def forward(self, q, k, v):
            return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default(
                q, k, v)[1]

    q = torch.randn(1, 2, 4, 8)
    ep = torch.export.export(_FlashLse().eval(), (q, q, q))
    plan = partition_exported(ep)
    assert "getitem_1" in plan.fallback_nodes, plan.fallback_nodes
    why = next(
        seg.fallback_reasons[n]
        for seg in plan.segments if seg.kind == "fallback"
        for n in seg.node_names if n == "getitem_1"
    )
    assert "flash_attention_for_cpu 输出下标 1 暂不支持" in why


def test_x58_embedding_bag_aux_output_diagnostic():
    class _EBAux(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(5, 4))

        def forward(self, idx, off):
            return torch.ops.aten.embedding_bag.padding_idx(
                self.weight, idx, off, False, 0, False, None, False, None)[1]

    idx = torch.tensor([1, 2], dtype=torch.long)
    off = torch.tensor([0], dtype=torch.long)
    ep = torch.export.export(_EBAux().eval(), (idx, off))
    plan = partition_exported(ep)
    assert "getitem_1" in plan.fallback_nodes, plan.fallback_nodes
    why = next(
        seg.fallback_reasons[n]
        for seg in plan.segments if seg.kind == "fallback"
        for n in seg.node_names if n == "getitem_1"
    )
    assert "embedding_bag 输出下标 1 暂不支持" in why


def test_x58_registry_contains_new_keys():
    for key in (
        "embedding_bag.padding_idx",
        "embedding_bag.default",
        "embedding_bag",
        "_scaled_dot_product_flash_attention_for_cpu.default",
        "_scaled_dot_product_flash_attention_for_cpu",
    ):
        assert key in _REGISTRY, key
    assert len(_REGISTRY) >= 472