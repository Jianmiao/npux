"""X2：TorchExportRunner 2.0（参数预置、fallback 整段、边界 staging、成本剪枝、缓存、降级）。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from npux.backends.npu import NpuBackend  # noqa: E402
from npux.frontend.torch_export import (  # noqa: E402
    TorchExportError,
    TorchExportRunner,
    partition_exported,
)
import npux.frontend.torch_export as te  # noqa: E402


class _TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        y = self.fc2(h)
        s = torch.special.i1(x).mean(dim=-1, keepdim=True)
        return y + s


def _npu_backend():
    b = NpuBackend()
    if not b.available():
        pytest.skip(f"NPU 不可用：{b._err}")
    return b


def _export(model, x):
    return torch.export.export(model.eval(), (x,))


def test_training_mode_is_rejected():
    model = _TinyNet().train()
    x = torch.randn(2, 8)
    with pytest.raises(TorchExportError, match="训练态"):
        TorchExportRunner.from_module(model, (x,), backend=_npu_backend(),
                                       fallback_device="cpu")


def test_runner_summary_and_fallback_graphmodule():
    torch.manual_seed(0)
    model = _TinyNet().eval()
    x = torch.randn(2, 8)
    runner = TorchExportRunner.from_module(
        model, (x,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        runner.compile()
        fb = [s for s in runner.plan.segments if s.kind == "fallback"]
        assert len(fb) == 1
        cached = runner._fallback_gms.get(fb[0].index)
        assert cached is not None, "fallback 段应成功构建 FX GraphModule"
        assert fb[0].inputs and fb[0].outputs

        out = runner.run(x)
        with torch.no_grad():
            ref = model(x)
        assert out.device.type == "cpu"
        assert not out.requires_grad
        assert (out - ref).abs().max().item() <= 5e-3

        # 稳态第二次运行：参数不重复搬运，trace 含边界/计算耗时字段。
        _ = runner.run(x)
        s = runner.summary()
        assert s["param_preloaded"] == len(runner.plan.parameter_names) > 0
        assert s["param_moves_per_run"] == 0
        assert s["param_bytes_on_device"] > 0
        assert s["compile_total_ms"] > 0
        assert s["blob_total_bytes"] > 0
        assert s["boundary_ms"] is not None and s["boundary_ms"] >= 0
        assert s["last_total_ms"] is not None
        assert s["npu_ratio"] == pytest.approx(5 / 6, abs=1e-3)
        assert s["segments"]
        npu_tr = [t for t in runner.last_trace if t["kind"] == "npu"]
        assert len(npu_tr) == 2
        assert all("boundary_ms" in t and "compute_ms" in t for t in npu_tr)
        assert all("stage_in_ms" in t and "stage_out_ms" in t for t in npu_tr)
        assert runner.last_trace[1]["nodes"] == ["special_i1"]
        assert runner.last_trace[1]["device"] == "cpu"
    finally:
        runner.close()


def test_cost_aware_pruning_merges_single_node_island():
    class Island(nn.Module):
        def forward(self, x):
            return torch.lgamma(torch.relu(torch.special.i0(x)))

    torch.manual_seed(1)
    model = Island().eval()
    x = torch.randn(2, 8)
    ep = torch.export.export(model, (x,))
    plan = partition_exported(ep)
    assert plan.pruned_nodes == ["relu"], plan.describe()
    assert [s.kind for s in plan.segments] == ["fallback"]
    assert "cost_model_pruned" in plan.pruned_reasons["relu"]
    assert len(plan.fallback_nodes) == 3

    plan_off = partition_exported(ep, cost_aware=False)
    assert [s.kind for s in plan_off.segments] == ["fallback", "npu", "fallback"]
    assert plan_off.pruned_nodes == []

    runner = TorchExportRunner(ep, backend=_npu_backend(), fallback_device="cpu")
    try:
        out = runner.run(x)
        ref = model(x)
        assert (out - ref).abs().max().item() <= 1e-6
        assert all(t["kind"] == "fallback" for t in runner.last_trace)
    finally:
        runner.close()


def test_compile_failure_degrades_to_fallback_and_strict_raises():
    torch.manual_seed(2)
    model = _TinyNet().eval()
    x = torch.randn(2, 8)
    ref = model(x)

    backend = _npu_backend()

    def boom(*args, **kwargs):
        raise RuntimeError("injected compile failure")

    backend.compile_blob = boom
    runner = TorchExportRunner.from_module(
        model, (x,), backend=backend, fallback_device="cpu",
        compile_cache=False, strict=False,
    )
    try:
        runner.compile()
        assert runner.degraded
        assert "injected compile failure" in runner.degrade_reason
        assert runner.compile_errors
        out = runner.run(x)
        assert (out - ref).abs().max().item() <= 1e-6
        assert all(t["kind"] == "fallback" for t in runner.last_trace)
        assert runner.summary()["degraded"] is True
        assert runner.summary()["npu_ratio"] == pytest.approx(5 / 6, abs=1e-3)  # 切分能力未变，但运行已降级
    finally:
        runner.close()

    backend2 = _npu_backend()
    backend2.compile_blob = boom
    strict_runner = TorchExportRunner.from_module(
        model, (x,), backend=backend2, fallback_device="cpu",
        compile_cache=False, strict=True,
    )
    try:
        with pytest.raises(TorchExportError, match="编译失败"):
            strict_runner.compile()
    finally:
        strict_runner.close()


def test_compile_cache_hits_on_second_runner():
    te._COMPILE_CACHE.clear()

    class CountingBackend(NpuBackend):
        compile_blob_calls = 0
        load_blob_calls = 0

        def compile_blob(self, *args, **kwargs):
            type(self).compile_blob_calls += 1
            return super().compile_blob(*args, **kwargs)

        def load_blob(self, *args, **kwargs):
            type(self).load_blob_calls += 1
            return super().load_blob(*args, **kwargs)

    torch.manual_seed(3)
    model1 = _TinyNet().eval()
    torch.manual_seed(3)
    model2 = _TinyNet().eval()
    x = torch.randn(2, 8)
    ep1 = torch.export.export(model1, (x,))
    ep2 = torch.export.export(model2, (x,))
    b1, b2 = CountingBackend(), CountingBackend()
    assert b1.available() and b2.available()
    r1 = TorchExportRunner(ep1, backend=b1, fallback_device="cpu")
    r2 = TorchExportRunner(ep2, backend=b2, fallback_device="cpu")
    try:
        r1.compile()
        assert CountingBackend.compile_blob_calls > 0
        assert r1.compile_cache_misses > 0 and r1.compile_cache_hits == 0
        calls_after_first = CountingBackend.compile_blob_calls
        r2.compile()
        assert CountingBackend.compile_blob_calls == calls_after_first
        assert r2.compile_cache_hits > 0 and r2.compile_cache_misses == 0
        out1, out2 = r1.run(x), r2.run(x)
        assert (out1 - out2).abs().max().item() == 0.0
        assert r1.compile_cache_keys.keys() == r2.compile_cache_keys.keys()
    finally:
        r1.close()
        r2.close()


def test_multi_output_tuple_result():
    class MultiOut(nn.Module):
        def forward(self, x):
            a = torch.sin(x)
            b = torch.relu(x) + x
            return a, b

    torch.manual_seed(4)
    model = MultiOut().eval()
    x = torch.randn(2, 8)
    runner = TorchExportRunner.from_module(
        model, (x,), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        out = runner.run(x)
        ref = model(x)
        assert isinstance(out, tuple) and len(out) == 2
        for a, b in zip(out, ref):
            assert (a - b).abs().max().item() <= 5e-3
    finally:
        runner.close()


def test_multi_input_nested_dict_output():
    class NestedIO(nn.Module):
        def forward(self, x, y):
            z = torch.sin(x) + torch.relu(y)
            return {"a": z, "b": (x + y, torch.cos(y))}

    torch.manual_seed(5)
    model = NestedIO().eval()
    x = torch.randn(2, 8)
    y = torch.randn(2, 8)
    runner = TorchExportRunner.from_module(
        model, (x, y), backend=_npu_backend(), fallback_device="cpu"
    )
    try:
        out = runner.run(x, y)
        ref = model(x, y)
        assert isinstance(out, dict) and set(out) == {"a", "b"}
        assert (out["a"] - ref["a"]).abs().max().item() <= 5e-3
        assert isinstance(out["b"], tuple) and len(out["b"]) == 2
        for a, b in zip(out["b"], ref["b"]):
            assert (a - b).abs().max().item() <= 5e-3
    finally:
        runner.close()