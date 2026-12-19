"""X1：ATen lowering 注册表、三个基准模型与首批算子 TorchExportRunner 对拍。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from npux.benchmarks import BENCH_MODELS, bench_example_inputs  # noqa: E402
from npux.frontend.aten_lowering import supported_keys  # noqa: E402
from npux.frontend.torch_export import (  # noqa: E402
    TorchExportRunner,
    partition_exported,
)


def _cos(a, b) -> float:
    return torch.nn.functional.cosine_similarity(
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


def _run_model(model, inputs, fallback_device: str = "cpu"):
    backend = _require_npu()
    runner = TorchExportRunner.from_module(
        model, inputs, backend=backend, fallback_device=fallback_device
    )
    try:
        runner.compile()
        out = runner.run(*inputs)
        with torch.no_grad():
            ref = model(*inputs)
        return runner, out, ref
    except Exception:
        runner.close()
        raise


class _TempPayload:
    """仅用于证明无磁盘权重新增：运行结束后清理。"""

    def __init__(self, root):
        self.root = root

    def snapshot(self):
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())


# ---------------------------------------------------------------------------
# 注册表与切分原因
# ---------------------------------------------------------------------------

def test_lowering_registry_covers_first_batch_ops():
    keys = set(supported_keys())
    required = {
        "view.default", "reshape.default", "permute.default", "transpose.int",
        "unsqueeze.default", "squeeze.default", "expand.default", "cat.default",
        "slice.Tensor", "select.int", "embedding.default", "pad.default",
        "<built-in function getitem>",
        "conv2d.default", "group_norm.default", "layer_norm.default",
        "batch_norm.default", "silu.default", "gelu.default", "sigmoid.default",
        "tanh.default", "softmax.int", "bmm.default", "addmm.default",
        "matmul.default", "mm.default", "mul.Tensor", "div.Tensor", "sub.Tensor",
        "neg.default", "exp.default", "sqrt.default", "rsqrt.default", "abs.default",
        "max_pool2d.default", "avg_pool2d.default",
        "upsample_nearest2d.vec", "upsample_bilinear2d.vec",
        "_to_copy.default", "arange.start_step", "zeros.default", "ones.default",
        "full.default",
    }
    missing = sorted(required - keys)
    assert missing == []


def test_unknown_operator_records_unsupported_lowering_and_falls_back():
    class I1Net(nn.Module):
        def forward(self, x):
            return torch.special.i1(x)

    model = I1Net().eval()
    x = torch.randn(2, 4)
    ep = torch.export.export(model, (x,))
    plan = partition_exported(ep)
    reasons = {k: v for s in plan.segments if s.kind == "fallback"
               for k, v in s.fallback_reasons.items()}
    assert any("unsupported_lowering:" in v for v in reasons.values())

    backend = _require_npu()
    runner = TorchExportRunner(ep, backend=backend, fallback_device="cpu")
    try:
        out = runner.run(x)
        with torch.no_grad():
            ref = model(x)
        assert _maxabs(out, ref) <= 1e-5
    finally:
        runner.close()


def test_capability_rejection_records_unsupported_capability():
    """能力表拒收的节点必须带 ``unsupported_capability:`` 原因回退。

    X21：sin/cos 已有多项式 lowering，不再是「能力表不收」的现成样本；这里用
    只认空能力表的桩后端把 ReLU 判成不支持，直接验证 capability 分支本身。
    """

    class _NoCapBackend:
        def supports(self, op):
            return False

    class ReluNet(nn.Module):
        def forward(self, x):
            return torch.relu(x)

    model = ReluNet().eval()
    x = torch.randn(2, 4)
    ep = torch.export.export(model, (x,))
    plan = partition_exported(ep, backend=_NoCapBackend())
    reasons = {k: v for s in plan.segments if s.kind == "fallback"
               for k, v in s.fallback_reasons.items()}
    assert reasons
    assert all(v.startswith("unsupported_capability:") for v in reasons.values())
    assert "Relu" in next(iter(reasons.values()))


# ---------------------------------------------------------------------------
# 三个基准模型：切分覆盖 + NPU 数值
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["TinyConvBlock", "TinyResBlock", "TinyDecoderBlock"])
def test_benchmark_partition_coverage_and_ir_vocabulary(name):
    torch.manual_seed(0)
    model = BENCH_MODELS[name]().eval()
    inputs = bench_example_inputs(name)
    ep = torch.export.export(model, inputs)
    plan = partition_exported(ep)

    n_call = sum(1 for n in ep.graph.nodes if n.op == "call_function")
    assert len(plan.fallback_nodes) == 0, plan.describe()
    assert len(plan.npu_nodes) == n_call
    assert len(plan.npu_nodes) / max(1, n_call) >= 0.80

    ir = {op for s in plan.npu_segments for op in s.ir_ops}
    if name == "TinyConvBlock":
        assert {"Conv", "GroupNormalization", "Sigmoid", "Mul", "MaxPool",
                "Flatten", "Gemm"} <= ir
    elif name == "TinyResBlock":
        assert {"GroupNormalization", "Sigmoid", "Mul", "Conv", "Add"} <= ir
    else:
        assert {"LayerNormalization", "Gemm", "Reshape", "Transpose", "MatMul",
                "Div", "Softmax", "Mul", "Erf", "Add"} <= ir

    for seg in plan.npu_segments:
        assert seg.graph is not None and seg.graph.weights
        assert all(hasattr(v, "shape") for v in seg.graph.weights.values())


@pytest.mark.parametrize("name", ["TinyConvBlock", "TinyResBlock", "TinyDecoderBlock"])
def test_benchmark_npu_runner_matches_torch(name):
    torch.manual_seed(0)
    model = BENCH_MODELS[name]().eval()
    inputs = bench_example_inputs(name)
    runner, out, ref = _run_model(model, inputs, fallback_device="cpu")
    try:
        assert all(t["kind"] == "npu" for t in runner.last_trace), runner.last_trace
        assert out.device.type == "cpu"
        assert tuple(out.shape) == tuple(ref.shape)
        cos = _cos(out, ref)
        diff = _maxabs(out, ref)
        # f32 NPU 原语（GroupNorm/Erf/Gemm）实测数值地板约 1e-3 量级；cos 门限按计划。
        assert cos >= 0.9999, f"{name} cos={cos} diff={diff}"
        assert diff <= 5e-3, f"{name} maxabs={diff}"
        out2 = runner.run(*inputs)
        assert _maxabs(out2, out) <= 1e-6
        assert runner.blob_bytes and all(v for v in runner.blob_bytes.values())
    finally:
        runner.close()


def test_tiny_conv_weights_stay_in_memory_only():
    torch.manual_seed(0)
    model = BENCH_MODELS["TinyConvBlock"]().eval()
    inputs = bench_example_inputs("TinyConvBlock")
    ep = torch.export.export(model, inputs)
    plan = partition_exported(ep)
    seg = plan.npu_segments[0]
    total_w = sum(int(v.nbytes) for v in seg.graph.weights.values())
    total_sd = sum(t.numel() * t.element_size() for t in ep.state_dict.values())
    assert total_w == total_sd
    assert all(type(v).__module__.startswith("numpy") for v in seg.graph.weights.values())


# ---------------------------------------------------------------------------
# 首批算子逐类 TorchExportRunner 对拍
# ---------------------------------------------------------------------------

class _ShapeOps(nn.Module):
    def forward(self, x):
        a = x.view(2, 3, 4).reshape(2, 12)
        b = a.transpose(0, 1).permute(1, 0)
        c = b.unsqueeze(1).unsqueeze(2).squeeze(2).squeeze(1)
        return c + a


def test_shape_ops_view_reshape_transpose_permute_unsqueeze_squeeze():
    torch.manual_seed(1)
    model = _ShapeOps().eval()
    x = torch.randn(2, 4, 3)
    runner, out, ref = _run_model(model, (x,))
    try:
        assert any(t["kind"] == "npu" for t in runner.last_trace)
        assert _cos(out, ref) >= 0.9999 and _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


class _SliceOps(nn.Module):
    def forward(self, x):
        y = x[:, :, 1:5]
        a, b = torch.split(y, 2, dim=2)
        c0, c1 = torch.chunk(y, 2, dim=2)
        sel = torch.select(y, 1, 0)
        return torch.cat([a, b, c0, c1], dim=2), sel


def test_slice_select_split_chunk_getitem_cat():
    torch.manual_seed(2)
    model = _SliceOps().eval()
    x = torch.randn(2, 4, 6)
    runner, out, ref = _run_model(model, (x,))
    try:
        if isinstance(out, tuple):
            diffs = [_maxabs(a, b) for a, b in zip(out, ref)]
            coss = [_cos(a, b) for a, b in zip(out, ref)]
            diff, cos = max(diffs), min(coss)
        else:
            diff, cos = _maxabs(out, ref), _cos(out, ref)
        assert cos >= 0.9999 and diff <= 5e-3
        ops = {op for s in runner.plan.npu_segments for op in s.ir_ops}
        assert {"Slice", "Concat", "Squeeze"} <= ops
    finally:
        runner.close()


class _ExpandOps(nn.Module):
    def forward(self, x):
        return x.unsqueeze(0).expand(2, 1, 4) + 1.0


def test_expand_and_unsqueeze_npu():
    torch.manual_seed(3)
    model = _ExpandOps().eval()
    x = torch.randn(1, 4)
    runner, out, ref = _run_model(model, (x,))
    try:
        assert {"Expand"} <= {op for s in runner.plan.npu_segments for op in s.ir_ops}
        assert _cos(out, ref) >= 0.9999 and _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


class _NormPoolOps(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(4)

    def forward(self, x):
        h = self.bn(x)
        h = F.avg_pool2d(h, 2)
        h = F.silu(h)
        h = F.gelu(h)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        return torch.sigmoid(h) * torch.tanh(h)


def test_batch_norm_pool_silu_gelu_resize_activations():
    torch.manual_seed(4)
    model = _NormPoolOps().eval()
    x = torch.randn(2, 4, 4, 4)
    runner, out, ref = _run_model(model, (x,))
    try:
        ops = {op for s in runner.plan.npu_segments for op in s.ir_ops}
        assert {"BatchNormalization", "AveragePool", "Sigmoid", "Erf",
                "Resize", "Mul", "Tanh"} <= ops
        assert _cos(out, ref) >= 0.9999 and _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


class _MatrixOps(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Linear(4, 4)
        self.w_bmm = nn.Parameter(torch.randn(2, 4, 5))
        self.w_mm = nn.Parameter(torch.randn(4, 5))
        self.w_addmm = nn.Parameter(torch.randn(4, 5))
        self.bias = nn.Parameter(torch.randn(5))

    def forward(self, x):
        a = self.w(x)                      # Gemm
        mm = torch.mm(x.reshape(6, 4), self.w_mm)       # MatMul
        bmm = torch.bmm(x, self.w_bmm)                  # MatMul
        addmm = torch.addmm(self.bias, x.reshape(6, 4), self.w_addmm).reshape(2, 3, 5)
        matmul = a.reshape(2, 3, 4) @ self.w_mm
        y = F.softmax(bmm, dim=-1) + addmm
        return y + mm.reshape(2, 3, 5) + matmul


def test_gemm_addmm_matmul_mm_bmm_softmax():
    torch.manual_seed(5)
    model = _MatrixOps().eval()
    x = torch.randn(2, 3, 4)
    runner, out, ref = _run_model(model, (x,))
    try:
        ops = {op for s in runner.plan.npu_segments for op in s.ir_ops}
        assert {"Gemm", "MatMul", "Softmax", "Add"} <= ops
        assert _cos(out, ref) >= 0.9999 and _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


class _ElemOps(nn.Module):
    def forward(self, x):
        y = x * 0.5 + (x - 1.0) / 2.0 - x
        y = -torch.exp(y) + torch.sqrt(torch.abs(x) + 1.0)
        y = y + torch.rsqrt(torch.abs(x) + 1.0)
        return y


def test_elementwise_mul_div_sub_neg_exp_sqrt_rsqrt_abs():
    torch.manual_seed(6)
    model = _ElemOps().eval()
    x = torch.randn(2, 4)
    runner, out, ref = _run_model(model, (x,))
    try:
        ops = {op for s in runner.plan.npu_segments for op in s.ir_ops}
        assert {"Mul", "Div", "Add", "Neg", "Exp", "Sqrt", "Abs"} <= ops
        assert _cos(out, ref) >= 0.9999 and _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


class _PadOps(nn.Module):
    def forward(self, x):
        return F.pad(x, (1, 2, 0, 1), value=0.25)


def test_constant_pad_npu():
    torch.manual_seed(7)
    model = _PadOps().eval()
    x = torch.randn(1, 2, 3, 3)
    runner, out, ref = _run_model(model, (x,))
    try:
        ops = {op for s in runner.plan.npu_segments for op in s.ir_ops}
        assert "Pad" in ops
        assert tuple(out.shape) == (1, 2, 4, 6)
        assert _cos(out, ref) >= 0.9999 and _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


class _EmbeddingOps(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16, 8)

    def forward(self, idx):
        return self.emb(idx) + 1.0


def test_embedding_gather_npu():
    torch.manual_seed(8)
    model = _EmbeddingOps().eval()
    idx = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
    runner, out, ref = _run_model(model, (idx,))
    try:
        ops = {op for s in runner.plan.npu_segments for op in s.ir_ops}
        assert {"Gather", "Add"} <= ops
        assert _cos(out, ref) >= 0.9999 and _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


class _ConstOps(nn.Module):
    def forward(self, x):
        const = torch.zeros(2, 4) + torch.ones(2, 4) * 2.0
        arange = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        return x + const + arange


def test_constant_constructors_inline_weights():
    torch.manual_seed(9)
    model = _ConstOps().eval()
    x = torch.randn(2, 4)
    runner, out, ref = _run_model(model, (x,))
    try:
        assert _cos(out, ref) >= 0.9999 and _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()


class _CastOps(nn.Module):
    def forward(self, x):
        return x.to(torch.float32) + 1.0


def test_same_dtype_cast_alias():
    torch.manual_seed(10)
    model = _CastOps().eval()
    x = torch.randn(2, 4)
    runner, out, ref = _run_model(model, (x,))
    try:
        assert _cos(out, ref) >= 0.9999 and _maxabs(out, ref) <= 5e-3
    finally:
        runner.close()