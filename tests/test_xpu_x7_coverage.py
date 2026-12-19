"""X7：扩大算子覆盖的验收。

两层口径，分开跑：
1. 图层（快，不需要 NPU）：一批算子族导出后必须**整段落在 NPU**，不允许回退；
2. 数值层（需要 NPU）：真的编译、真的跑，和 PyTorch 逐值对拍。

负向样本同样要守住：atan（X21 起 sin/cos 已有多项式 lowering）、f32→f16 cast、
aten.gather 这类「明知不该下沉」的，
必须继续回退并给出可读原因——扩覆盖不等于放松准确性。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from npux.frontend.aten_lowering import LoweringUnsupported, lower_aten  # noqa: E402
from npux.frontend.torch_export import TorchExportRunner, partition_exported  # noqa: E402


def _cos(a, b) -> float:
    return F.cosine_similarity(
        a.detach().double().flatten(), b.detach().double().flatten(), dim=0
    ).item()


def _maxabs(a, b) -> float:
    return float((a.detach() - b.detach()).abs().max().item())


def _require_npu():
    from npux.backends.npu import NpuBackend

    backend = NpuBackend()
    if not backend.available():
        pytest.skip(f"NPU 不可用：{getattr(backend, '_err', '')}")
    return backend


def _wrap(fn):
    class _M(nn.Module):
        def forward(self, x):
            return fn(x)

    return _M().eval()


def _partition(module, inputs):
    ep = torch.export.export(module.eval(), inputs, strict=False)
    return partition_exported(ep)


class _EinsumIJJK(nn.Module):
    """双操作数 einsum 收缩（attention 里最常见的形态）。"""

    def forward(self, x, y):
        return torch.einsum("ij,jk->ik", x, y)


def _x2():
    return torch.randn(2, 8)


def _x8():
    return torch.randn(8, 8)


def _pos2():
    return torch.rand(2, 8) + 0.5


def _x4():
    return torch.randn(2, 4, 8, 8)


def _xattn():
    return torch.randn(2, 4, 6, 16)


# ---------------------------------------------------------------------------
# 1. 图层：整段落 NPU
# ---------------------------------------------------------------------------

_GRAPH_CASES = [
    # 激活
    ("hardswish", lambda x: F.hardswish(x), _x2),
    ("hardsigmoid", lambda x: F.hardsigmoid(x), _x2),
    ("leaky_relu", lambda x: F.leaky_relu(x, 0.01), _x2),
    ("elu", lambda x: F.elu(x, 1.0), _x2),
    ("selu", lambda x: F.selu(x), _x2),
    ("softsign", lambda x: F.softsign(x), _x2),
    ("gelu_tanh", lambda x: F.gelu(x, approximate="tanh"), _x2),
    ("mish", lambda x: F.mish(x), _x2),
    ("softplus", lambda x: F.softplus(x), _x2),
    ("log_sigmoid", lambda x: F.logsigmoid(x), _x2),
    ("log", lambda x: torch.log(x), _pos2),
    ("log1p", lambda x: torch.log1p(x), _pos2),
    ("pow_scalar", lambda x: torch.pow(x, 2.0), _x2),
    ("square", lambda x: torch.square(x), _x2),
    ("reciprocal", lambda x: torch.reciprocal(x), _pos2),
    ("floor", lambda x: torch.floor(x), _x2),
    ("ceil", lambda x: torch.ceil(x), _x2),
    ("clamp", lambda x: torch.clamp(x, -1.0, 1.0), _x2),
    ("clamp_min", lambda x: torch.clamp_min(x, 0.0), _x2),
    ("hardtanh", lambda x: F.hardtanh(x, 0.0, 6.0), _x2),
    ("dropout_eval", lambda x: F.dropout(x, 0.1, training=False), _x2),
    # 逐元素
    ("rsub", lambda x: torch.rsub(x, 1.0), _x2),
    ("addcmul", lambda x: torch.addcmul(x, x, x, value=0.5), _x2),
    ("lerp", lambda x: torch.lerp(x, x * 2, 0.25), _x2),
    ("zeros_like_add", lambda x: x + torch.zeros_like(x), _x2),
    ("ones_like_mul", lambda x: x * torch.ones_like(x), _x2),
    ("full_like_add", lambda x: x + torch.full_like(x, 2.0), _x2),
    # 矩阵
    ("einsum_bnd_bmd", lambda x: torch.einsum("bnd,bmd->bnm", x, x), lambda: torch.randn(2, 8, 16)),
    ("einsum_ij_jk", _EinsumIJJK(), (_x8, _x8)),
    ("sdpa", lambda x: F.scaled_dot_product_attention(x, x, x), _xattn),
    # 归一化
    ("instance_norm", lambda x: F.instance_norm(x), _x4),
    ("batch_norm_literal", lambda x: F.batch_norm(
        x, torch.zeros(4), torch.ones(4), training=False), _x4),
    ("rms_norm", lambda x: F.rms_norm(x, (8,), None, None), _x2),
    ("group_norm", lambda x: F.group_norm(x, 2), _x4),
    # 归约
    ("sum_dim", lambda x: x.sum(dim=-1), _x2),
    ("sum_all", lambda x: x.sum(), _x2),
    ("amax", lambda x: x.amax(dim=-1, keepdim=True), _x2),
    ("amin", lambda x: x.amin(dim=-1, keepdim=True), _x2),
    ("log_softmax", lambda x: F.log_softmax(x, dim=-1), _x2),
    # 卷积 / 池化
    ("conv_transpose2d", nn.ConvTranspose2d(4, 4, 2, stride=2), _x4),
    ("adaptive_avg_pool_1x1", lambda x: F.adaptive_avg_pool2d(x, (1, 1)), _x4),
    # 形状 / 索引
    ("stack", lambda x: torch.stack([x, x], dim=0), _x2),
    ("clone", lambda x: x.clone(), _x2),
    ("contiguous", lambda x: x.transpose(0, 1).contiguous(), _x2),
    ("narrow", lambda x: x.narrow(1, 2, 3), _x2),
]


@pytest.mark.parametrize("name,fn,inp", _GRAPH_CASES, ids=[c[0] for c in _GRAPH_CASES])
def test_x7_case_fully_on_npu(name, fn, inp):
    torch.manual_seed(0)
    module = fn if isinstance(fn, nn.Module) else _wrap(fn)
    inputs = tuple(f() for f in inp) if isinstance(inp, tuple) else (inp(),)
    plan = _partition(module, inputs)
    reasons = {}
    for seg in plan.segments:
        if seg.kind == "fallback":
            reasons.update({n: seg.fallback_reasons.get(n, "fallback") for n in seg.node_names})
    assert plan.fallback_nodes == [], f"{name} 仍有回退：{reasons}"
    assert plan.npu_nodes, f"{name} 没有任何节点落在 NPU"


# ---------------------------------------------------------------------------
# 2. 数值层：真跑 NPU 对拍
# ---------------------------------------------------------------------------

_NUMERIC_CASES = [
    ("hardswish", lambda x: F.hardswish(x), _x2, 5e-3),
    ("hardsigmoid", lambda x: F.hardsigmoid(x), _x2, 5e-3),
    ("leaky_relu", lambda x: F.leaky_relu(x, 0.01), _x2, 5e-3),
    ("elu", lambda x: F.elu(x, 1.0), _x2, 5e-3),
    ("selu", lambda x: F.selu(x), _x2, 5e-3),
    ("softsign", lambda x: F.softsign(x), _x2, 5e-3),
    ("gelu_tanh", lambda x: F.gelu(x, approximate="tanh"), _x2, 5e-3),
    ("mish", lambda x: F.mish(x), _x2, 5e-3),
    ("softplus", lambda x: F.softplus(x), _x2, 5e-3),
    ("log", lambda x: torch.log(x), _pos2, 5e-3),
    ("pow", lambda x: torch.pow(x, 2.0), _x2, 5e-3),
    ("clamp", lambda x: torch.clamp(x, -1.0, 1.0), _x2, 5e-3),
    ("rsub", lambda x: torch.rsub(x, 1.0), _x2, 5e-3),
    ("addcmul", lambda x: torch.addcmul(x, x, x, value=0.5), _x2, 5e-3),
    ("lerp", lambda x: torch.lerp(x, x * 2, 0.25), _x2, 5e-3),
    ("sum_dim", lambda x: x.sum(dim=-1), _x2, 5e-3),
    ("amax", lambda x: x.amax(dim=-1, keepdim=True), _x2, 5e-3),
    ("amin", lambda x: x.amin(dim=-1, keepdim=True), _x2, 5e-3),
    ("log_softmax", lambda x: F.log_softmax(x, dim=-1), _x2, 5e-3),
    ("instance_norm", lambda x: F.instance_norm(x), _x4, 5e-3),
    ("rms_norm", lambda x: F.rms_norm(x, (8,), None, None), _x2, 5e-3),

    ("sdpa", lambda x: F.scaled_dot_product_attention(x, x, x), _xattn, 1e-2),
    ("stack", lambda x: torch.stack([x, x], dim=0), _x2, 5e-3),
    ("narrow", lambda x: x.narrow(1, 2, 3), _x2, 5e-3),

    ("adaptive_avg_pool_1x1", lambda x: F.adaptive_avg_pool2d(x, (1, 1)), _x4, 5e-3),
]


@pytest.mark.parametrize(
    "name,fn,inp,tol", _NUMERIC_CASES, ids=[c[0] for c in _NUMERIC_CASES]
)
def test_x7_numeric_matches_torch(name, fn, inp, tol):
    backend = _require_npu()
    torch.manual_seed(0)
    module = _wrap(fn)
    x = inp()
    runner = TorchExportRunner.from_module(module, (x,), backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(x)
        with torch.no_grad():
            ref = module(x)
        c = _cos(out, ref)
        m = _maxabs(out, ref)
        assert c >= 0.9999 and m <= tol, f"{name}: cos={c:.9f} maxabs={m:.3e} 超阈"
    finally:
        runner.close()


def test_x7_einsum_numeric():
    backend = _require_npu()
    torch.manual_seed(0)
    module = _EinsumIJJK().eval()
    x, y = torch.randn(8, 8), torch.randn(8, 8)
    runner = TorchExportRunner.from_module(module, (x, y), backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(x, y)
        with torch.no_grad():
            ref = module(x, y)
        assert _cos(out, ref) >= 0.9999
        assert _maxabs(out, ref) <= 1e-2
    finally:
        runner.close()


def test_x7_sdpa_qkv_distinct_numeric():
    """q/k/v 不同张量的 sdpa（真实注意力形态）必须正确。"""
    backend = _require_npu()
    torch.manual_seed(0)

    class _S(nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v)

    module = _S().eval()
    q, k, v = torch.randn(2, 4, 6, 16), torch.randn(2, 4, 6, 16), torch.randn(2, 4, 6, 16)
    runner = TorchExportRunner.from_module(module, (q, k, v), backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(q, k, v)
        with torch.no_grad():
            ref = module(q, k, v)
        assert _cos(out, ref) >= 0.9999
        assert _maxabs(out, ref) <= 1e-2
    finally:
        runner.close()


def test_x7_baddbmm_numeric():
    backend = _require_npu()
    torch.manual_seed(0)

    class _B(nn.Module):
        def forward(self, x, a, b):
            return torch.baddbmm(x, a, b, beta=0.5, alpha=2.0)

    module = _B().eval()
    x, a, b = torch.randn(2, 4, 5), torch.randn(2, 4, 6), torch.randn(2, 6, 5)
    runner = TorchExportRunner.from_module(module, (x, a, b), backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(x, a, b)
        with torch.no_grad():
            ref = module(x, a, b)
        assert _cos(out, ref) >= 0.9999
        assert _maxabs(out, ref) <= 1e-2
    finally:
        runner.close()


def test_x7_conv_transpose_numeric():
    backend = _require_npu()
    torch.manual_seed(0)
    module = nn.ConvTranspose2d(4, 5, 3, stride=2, padding=1, output_padding=1).eval()
    x = torch.randn(1, 4, 8, 8)
    runner = TorchExportRunner.from_module(module, (x,), backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(x)
        with torch.no_grad():
            ref = module(x)
        assert _cos(out, ref) >= 0.9999
        assert _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# 3. 负向：该回退的还得回退
# ---------------------------------------------------------------------------

def test_x7_lgamma_still_falls_back():
    """X21 把 sin/cos 换成了多项式 lowering、X59 又补齐了 atan；负向样本改用仍无 lowering 的 lgamma。"""
    plan = _partition(_wrap(torch.lgamma), (_x2(),))
    assert plan.npu_nodes == []
    reasons = " ".join(
        r for seg in plan.segments if seg.kind == "fallback" for r in seg.fallback_reasons.values()
    )
    assert "unsupported_lowering" in reasons and "lgamma" in reasons


def test_x7_float_cast_to_bf16_still_falls_back():
    """X12 放开的是 f32↔f16；bf16 没有落地通道，仍然回退。"""
    plan = _partition(_wrap(lambda x: x.to(torch.bfloat16)), (_x2(),))
    assert plan.npu_nodes == []
    reasons = " ".join(
        r for seg in plan.segments if seg.kind == "fallback" for r in seg.fallback_reasons.values()
    )
    assert "bfloat16" in reasons


def test_x7_gather_lowers_to_gather_elements():
    """X12 起 gather 走 IR GatherElements（逐元素语义），不再是"语义不一致"。"""
    idx = torch.zeros(2, 1, dtype=torch.long)
    plan = _partition(_wrap(lambda x: torch.gather(x, 1, idx)), (_x2(),))
    assert not plan.fallback_nodes, plan.fallback_nodes
    assert any("GatherElements" in seg.ir_ops for seg in plan.npu_segments)


def test_x7_gather_is_not_silently_onnx_gather():
    """IR 里必须是 GatherElements（逐元素），不能是 ONNX 语义的 Gather（拼接）。"""
    idx = torch.zeros(2, 1, dtype=torch.long)
    plan = _partition(_wrap(lambda x: torch.gather(x, 1, idx)), (_x2(),))
    ops = [op for seg in plan.npu_segments for op in seg.ir_ops]
    assert "GatherElements" in ops
    assert "Gather" not in ops


def test_x7_einsum_diagonal_rejected():
    """单输入内重复下标（对角）不猜语义，直接明确拒绝。"""
    class _M(nn.Module):
        def forward(self, x):
            return torch.einsum("ii->i", x)

    ep = torch.export.export(_M().eval(), (_x8(),), strict=False)
    node = next(n for n in ep.graph.nodes
                if n.op == "call_function" and "einsum" in str(n.target))
    with pytest.raises(LoweringUnsupported):
        lower_aten(node, {})


class _IndexSelect(nn.Module):
    """索引走 buffer（等价于真实模型里的常量索引表）。"""

    def __init__(self):
        super().__init__()
        self.register_buffer("idx", torch.tensor([0, 2], dtype=torch.long))

    def forward(self, x):
        return torch.index_select(x, 1, self.idx)


def test_x7_index_select_with_buffer_index_fully_on_npu():
    plan = _partition(_IndexSelect().eval(), (_x2(),))
    assert plan.fallback_nodes == [], plan.pruned_reasons
    assert plan.npu_nodes


def test_x7_index_select_numeric():
    backend = _require_npu()
    torch.manual_seed(0)
    module = _IndexSelect().eval()
    x = _x2()
    runner = TorchExportRunner.from_module(module, (x,), backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(x)
        with torch.no_grad():
            ref = module(x)
        assert _cos(out, ref) >= 0.9999
        assert _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


def test_x7_sdpa_gqa_lowered_x58():
    """X58 起真 GQA 已下沉（Gather 重复 kv 头）；head 数不整除才拒绝。"""
    class _M(nn.Module):
        def forward(self, q, k, v):
            mask = torch.zeros(6, 6)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)

    ep = torch.export.export(
        _M().eval(),
        (torch.randn(2, 4, 6, 16), torch.randn(2, 2, 6, 16), torch.randn(2, 2, 6, 16)),
        strict=False,
    )
    sdpa = next(n for n in ep.graph.nodes
                if n.op == "call_function" and "scaled_dot_product" in str(n.target))
    low = lower_aten(sdpa, {})
    ir_types = [op.ir_type for op in low.ops]
    assert "Gather" in ir_types and "MatMul" in ir_types

def test_x7_same_operand_matmul_rejected():
    """x @ x 会被 vpux 折成 xᵀx（实测 cos 0.31），必须拒绝而不是给出错值。"""
    class _M(nn.Module):
        def forward(self, x):
            return x @ x

    ep = torch.export.export(_M().eval(), (_x8(),), strict=False)
    matmul = next(
        n for n in ep.graph.nodes
        if n.op == "call_function" and ("matmul." in str(n.target) or n.target == torch.ops.aten.mm.default)
    )
    with pytest.raises(LoweringUnsupported):
        lower_aten(matmul, {})
