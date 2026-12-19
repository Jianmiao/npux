"""X4：动态 shape 分桶、控制流/导出失败回退与异常语义。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from npux.backends.npu import NpuBackend  # noqa: E402
from npux.frontend.torch_export import TorchExportError, TorchExportRunner  # noqa: E402


def _npu_backend():
    b = NpuBackend()
    if not b.available():
        pytest.skip(f"NPU 不可用：{b._err}")
    return b


def _close(out, ref, atol=5e-3):
    assert isinstance(out, torch.Tensor)
    assert out.shape == ref.shape
    assert torch.isfinite(out).all()
    maxabs = (out - ref).abs().max().item()
    assert maxabs <= atol, f"maxabs={maxabs}"
    cos = torch.nn.functional.cosine_similarity(
        out.reshape(-1).double(), ref.reshape(-1).double(), dim=0
    ).item()
    assert cos >= 0.9999, f"cos={cos}"


class _DynMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class _BranchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        h = self.fc(x)
        if h.sum() > 0:
            return h * 2.0
        return h - 1.0


class _CondNet(nn.Module):
    def forward(self, x):
        return torch.cond(
            x.sum() > 0,
            lambda t: t + 1.0,
            lambda t: t - 1.0,
            (x,),
        )


class _OptionalNet(nn.Module):
    def forward(self, x, y=None):
        if y is None:
            return x + 1.0
        return x + y


class _LoopNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        h = x
        for _ in range(3):
            h = self.fc(h)
        return h


class _CumsumNet(nn.Module):
    """X13 之前 cumsum 是「未适配」样本；现在它已下沉，改由 _UnsupportedNet 承担负向角色。"""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        h = self.fc(x)
        return torch.cumsum(h, dim=-1)


class _UnsupportedNet(nn.Module):
    """仍是已知回退：grid_sample.default 没有 NPU lowering（sort 已于 X50 支持）。"""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        feat = self.fc(x).reshape(2, 1, 2, 4)
        grid = torch.zeros(2, 2, 2, 2, dtype=feat.dtype, device=feat.device)
        return torch.nn.functional.grid_sample(
            feat, grid, align_corners=False
        ).reshape(2, 4)


class _InplaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        y = self.fc(x).clone()
        y.add_(1.0)
        return torch.relu(y)


def test_dynamic_batch_buckets_and_export_cache_hits(monkeypatch):
    torch.manual_seed(0)
    model = _DynMLP().eval()
    x_base = torch.randn(2, 8)
    runner = TorchExportRunner.from_module(
        model, (x_base,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        runner.compile()
        with torch.no_grad():
            got_base = runner.run(x_base)
            _close(got_base, model(x_base))
        assert runner.summary()["buckets_compiled"] == 0

        calls = {"n": 0}
        real_export = torch.export.export

        def counted(*args, **kwargs):
            calls["n"] += 1
            return real_export(*args, **kwargs)

        monkeypatch.setattr(torch.export, "export", counted)
        x1 = torch.randn(1, 8)
        x4 = torch.randn(4, 8)
        with torch.no_grad():
            _close(runner.run(x1), model(x1))
            _close(runner.run(x4), model(x4))
        assert calls["n"] == 2, "每个新 shape 只应重新 export 一次"
        sig1 = (((1, 8), "float32"),)
        assert sig1 in runner._buckets
        child = runner._buckets[sig1]["runner"]
        compile_ms_before = dict(child.compile_ms)

        with torch.no_grad():
            _close(runner.run(x1), model(x1))
        assert calls["n"] == 2, "缓存命中不应再次 export/编译"
        assert runner._buckets[sig1]["runner"] is child
        assert dict(child.compile_ms) == compile_ms_before
        s = runner.summary()
        assert s["buckets_compiled"] == 2
        assert s["bucket_misses"] == 2
        assert s["bucket_hits"] == 1
        assert s["active_bucket"] == str(sig1)
        assert s["npu_nodes"] > 0
        assert s["max_bucket_elems"] == 1_000_000
        assert len(s["bucket_shapes"]) == 2
    finally:
        runner.close()


def test_dynamic_shape_out_of_bucket_falls_back_safely():
    torch.manual_seed(1)
    model = _DynMLP().eval()
    x_base = torch.randn(2, 8)
    runner = TorchExportRunner.from_module(
        model,
        (x_base,),
        backend=_npu_backend(),
        fallback_device="cpu",
        max_bucket_elems=32,
    )
    try:
        x_big = torch.randn(8, 8)
        with torch.no_grad():
            out = runner.run(x_big)
            ref = model(x_big)
        assert torch.equal(out, ref), "超桶 shape 应由纯 PyTorch fallback 精确执行"
        s = runner.summary()
        assert s["bucket_eager_fallbacks"] == 1
        assert s["last_trace"][0]["kind"] == "fallback"
        assert s["last_trace"][0]["reason"] == "shape_out_of_bucket"
    finally:
        runner.close()


def test_static_export_runner_rejects_shape_and_dtype_mismatch():
    torch.manual_seed(2)
    model = _DynMLP().eval()
    x = torch.randn(2, 8)
    ep = torch.export.export(model, (x,))
    runner = TorchExportRunner(
        ep, backend=_npu_backend(), fallback_device="cpu", compile_now=True
    )
    try:
        with pytest.raises(TorchExportError, match="shape/dtype"):
            runner.run(torch.randn(4, 8))
        with pytest.raises(TorchExportError, match="shape/dtype"):
            runner.run(x.double())
        with pytest.raises(TorchExportError, match="模型需要"):
            runner.run(x, x)
        with pytest.raises(TorchExportError, match="模型需要"):
            runner.run()
        with pytest.raises(TorchExportError, match="无法转换为张量"):
            runner.run("not-a-tensor")
    finally:
        runner.close()


def test_data_dependent_branch_falls_back_to_eager_module():
    torch.manual_seed(3)
    model = _BranchNet().eval()
    x = torch.randn(2, 8)
    runner = TorchExportRunner.from_module(
        model, (x,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        assert runner._eager_module is model
        assert runner.degraded is True
        assert runner.degrade_reason.startswith("export_failed")
        pos = torch.abs(x) + 1.0
        neg = -torch.abs(x) - 1.0
        with torch.no_grad():
            out_pos = runner.run(pos)
            ref_pos = model(pos)
            out_neg = runner.run(neg)
            ref_neg = model(neg)
        assert torch.equal(out_pos, ref_pos)
        assert torch.equal(out_neg, ref_neg)
        assert not out_pos.requires_grad
        s = runner.summary()
        assert s["eager_fallback"] is True
        assert s["degraded"] is True
        assert s["buckets_compiled"] == 0
        assert s["last_trace"][0]["kind"] == "fallback"
        assert s["last_trace"][0]["reason"].startswith("export_failed")
        assert s["disk_weight_bytes_written"] == 0
    finally:
        runner.close()

    with pytest.raises(TorchExportError, match="torch.export 失败"):
        TorchExportRunner.from_module(
            model, (x,), backend=_npu_backend(), fallback_device="cpu", strict=True
        )


def test_torch_cond_falls_back_to_eager_module():
    torch.manual_seed(4)
    model = _CondNet().eval()
    x = torch.randn(2, 8)
    runner = TorchExportRunner.from_module(
        model, (x,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        assert runner._eager_module is model
        assert runner.degrade_reason.startswith("control_flow:")
        pos = torch.abs(x) + 1.0
        neg = -torch.abs(x) - 1.0
        with torch.no_grad():
            assert torch.equal(runner.run(pos), model(pos))
            assert torch.equal(runner.run(neg), model(neg))
        assert runner.summary()["eager_fallback"] is True
    finally:
        runner.close()


def test_static_for_loop_exports_and_runs_on_npu():
    torch.manual_seed(5)
    model = _LoopNet().eval()
    x = torch.randn(2, 8)
    runner = TorchExportRunner.from_module(
        model, (x,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        assert runner._eager_module is None
        assert len(runner.plan.npu_nodes) >= 3
        with torch.no_grad():
            _close(runner.run(x), model(x))
        with torch.no_grad():
            x3 = torch.randn(3, 8)
            _close(runner.run(x3), model(x3))
        assert runner.summary()["bucket_misses"] == 1
    finally:
        runner.close()


def test_optional_input_fallback_and_unknown_op_fallback():
    torch.manual_seed(6)
    opt = _OptionalNet().eval()
    x = torch.randn(2, 8)
    y = torch.randn(2, 8)
    r_opt = TorchExportRunner.from_module(
        opt, (x,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        with torch.no_grad():
            _close(r_opt.run(x), opt(x))
            out = r_opt.run(x, y)
            assert torch.equal(out, opt(x, y))
        assert "non_tensor_or_optional_args" in r_opt.last_trace[0]["reason"]
    finally:
        r_opt.close()

    srt = _UnsupportedNet().eval()
    r_srt = TorchExportRunner.from_module(
        srt, (x,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        r_srt.compile()
        reasons = [
            why
            for seg in r_srt.plan.segments
            for why in seg.fallback_reasons.values()
        ]
        assert any(r.startswith("unsupported_lowering:") for r in reasons), reasons
        with torch.no_grad():
            _close(r_srt.run(x), srt(x))
        assert r_srt.summary()["fallback_nodes"] >= 1
    finally:
        r_srt.close()


def test_inplace_alias_random_and_input_count_semantics():
    torch.manual_seed(7)
    x = torch.randn(2, 8)
    x_orig = x.clone()

    model = _InplaceNet().eval()
    runner = TorchExportRunner.from_module(
        model, (x,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        with torch.no_grad():
            out = runner.run(x)
            ref = model(x)
        assert torch.equal(x, x_orig), "inplace 操作不应修改调用方输入"
        _close(out, ref)
    finally:
        runner.close()

    class _AliasNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, a, b):
            return self.fc(a + b) + a

    alias = _AliasNet().eval()
    r_alias = TorchExportRunner.from_module(
        alias, (x, x), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        with torch.no_grad():
            out = r_alias.run(x, x)
            ref = alias(x, x)
        _close(out, ref)
        assert torch.equal(x, x_orig)
    finally:
        r_alias.close()

    class _RandNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x):
            h = torch.relu(self.fc(x))
            return h + torch.rand_like(h)

    rng = _RandNet().eval()
    r_rand = TorchExportRunner.from_module(
        rng, (x,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        with torch.no_grad():
            a = r_rand.run(x)
            b = r_rand.run(x)
        assert a.shape == x.shape == b.shape
        assert not torch.equal(a, b), "随机算子每次调用应产生不同结果"
        assert torch.equal(x, x_orig), "输入不应被改写"
    except Exception:
        raise
    finally:
        r_rand.close()


def test_bucket_eviction_and_close_cleanup():
    torch.manual_seed(8)
    model = _DynMLP().eval()
    x_base = torch.randn(2, 8)
    runner = TorchExportRunner.from_module(
        model,
        (x_base,),
        backend=_npu_backend(),
        fallback_device="cpu",
        max_buckets=2,
    )
    try:
        shapes = [(1, 8), (4, 8), (3, 8)]
        for shape in shapes:
            xt = torch.randn(*shape)
            with torch.no_grad():
                _close(runner.run(xt), model(xt))
            assert len(runner._buckets) <= 2
        sig1 = (((1, 8), "float32"),)
        assert sig1 not in runner._buckets, "最旧桶应被逐出"
        assert runner.summary()["buckets_compiled"] == 2
        misses_before = runner.bucket_misses
        x1 = torch.randn(1, 8)
        with torch.no_grad():
            _close(runner.run(x1), model(x1))
        assert runner.bucket_misses == misses_before + 1, "被逐出的 shape 需重新建桶"
    finally:
        runner.close()
    assert len(runner._buckets) == 0