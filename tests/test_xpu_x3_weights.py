"""X3：权重与内存守住初衷（共享 host 视图、临时拷贝释放、无磁盘权重、精度守卫）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from npux.backends.npu import NpuBackend  # noqa: E402
from npux.benchmarks import BENCH_MODELS, bench_example_inputs  # noqa: E402
from npux.frontend.torch_export import (  # noqa: E402
    TorchExportRunner,
    partition_exported,
)


def _npu_backend():
    b = NpuBackend()
    if not b.available():
        pytest.skip(f"NPU 不可用：{b._err}")
    return b


def test_benchmark_weights_share_host_memory_and_write_no_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = BENCH_MODELS["TinyConvBlock"]().eval()
    x = bench_example_inputs("TinyConvBlock")[0]

    ep = torch.export.export(model, (x,))
    plan = partition_exported(ep, backend=_npu_backend())
    sd_tensors = [t.detach().numpy() for t in model.state_dict().values()]
    shared = [
        np.shares_memory(arr, s)
        for seg in plan.npu_segments
        for arr in seg.graph.weights.values()
        for s in sd_tensors
    ]
    assert any(shared), "NPU IR 权重应直接引用 state_dict 的 host 内存视图"
    stats = plan.weight_stats
    assert stats["weight_view_bytes"] == stats["weight_total_bytes"] > 0
    assert stats["weight_copy_bytes"] == 0
    assert stats["unsupported_weight_dtypes"] == {}

    runner = TorchExportRunner(
        ep, backend=_npu_backend(), fallback_device="cpu", compile_now=True
    )
    try:
        out = runner.run(x)
        with torch.no_grad():
            ref = model(x)
        assert (out - ref).abs().max().item() <= 5e-3
        s = runner.summary()
        assert s["weight_total_bytes"] == stats["weight_total_bytes"]
        assert s["weight_host_view_bytes"] == s["weight_total_bytes"]
        assert s["weight_host_copy_bytes_peak"] == 0
        assert s["weight_host_copy_bytes_live"] == 0
        assert s["disk_weight_bytes_written"] == 0
        assert s["weight_files_written"] == 0
        # 运行后工作目录（临时 cwd）里没有任何新文件（权重/缓存/临时文件都不得落盘）
        assert list(tmp_path.rglob("*")) == []
    finally:
        runner.close()


def test_noncontiguous_weight_copy_is_released_after_compile():
    class NonContiguousWeight(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 16).t())  # (16, 8) 非连续

        def forward(self, x):
            return x @ self.w

    torch.manual_seed(1)
    model = NonContiguousWeight().eval()
    assert not model.w.is_contiguous()
    x = torch.randn(2, 16)
    ep = torch.export.export(model, (x,))
    plan = partition_exported(ep, backend=_npu_backend())
    stats = plan.weight_stats
    assert stats["weight_copy_bytes"] == model.w.numel() * model.w.element_size()
    assert stats["copied_weight_names"] == ["p_w"]
    assert not any(
        np.shares_memory(arr, model.w.detach().numpy())
        for seg in plan.npu_segments
        for arr in seg.graph.weights.values()
    )

    runner = TorchExportRunner(
        ep, backend=_npu_backend(), fallback_device="cpu", compile_now=True
    )
    try:
        s = runner.summary()
        assert s["weight_host_copy_bytes_peak"] == stats["weight_copy_bytes"]
        assert s["weight_host_copy_bytes_released"] == stats["weight_copy_bytes"]
        assert s["weight_host_copy_bytes_live"] == 0
        # 临时拷贝已从 NPU IR 图中释放
        assert all(
            "p_w" not in seg.graph.weights for seg in runner.plan.npu_segments
        )
        out = runner.run(x)
        with torch.no_grad():
            ref = model(x)
        cos = torch.nn.functional.cosine_similarity(
            out.flatten().double(), ref.flatten().double(), dim=0
        ).item()
        assert cos >= 0.9999
        assert (out - ref).abs().max().item() <= 1e-2
    finally:
        runner.close()


def test_bf16_model_falls_back_without_silent_truncation():
    class BF16Linear(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)

        def forward(self, x):
            return torch.relu(self.fc(x))

    torch.manual_seed(2)
    model = BF16Linear().to(torch.bfloat16).eval()
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    ep = torch.export.export(model, (x,))
    plan = partition_exported(ep)
    assert plan.npu_nodes == []
    assert len(plan.fallback_nodes) >= 2
    reasons = " ".join(plan.pruned_reasons.values()) + " ".join(
        r for seg in plan.segments for r in seg.fallback_reasons.values()
    )
    assert "bfloat16" in reasons
    assert plan.weight_stats["unsupported_weight_dtypes"].get("bfloat16", 0) >= 1

    runner = TorchExportRunner(ep, fallback_device="cpu", compile_cache=False)
    try:
        out = runner.run(x)
        with torch.no_grad():
            ref = model(x)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, ref)
        assert all(t["kind"] == "fallback" for t in runner.last_trace)
        s = runner.summary()
        assert s["unsupported_weight_dtypes"].get("bfloat16", 0) >= 1
        assert s["weight_files_written"] == 0
    finally:
        runner.close()


def test_mixed_precision_cast_falls_back_and_keeps_semantics():
    class MixedCast(nn.Module):
        def forward(self, x):
            h = x.to(torch.float16)
            y = h.to(torch.float32)
            return y + x

    torch.manual_seed(3)
    model = MixedCast().eval()
    x = torch.randn(2, 8)
    ep = torch.export.export(model, (x,))
    plan = partition_exported(ep, backend=_npu_backend())
    fb_reasons = {
        n: why for seg in plan.segments if seg.kind == "fallback"
        for n, why in seg.fallback_reasons.items()
    }
    assert any("cast" in why for why in fb_reasons.values()), fb_reasons
    assert all("Cast" not in seg.ir_ops for seg in plan.npu_segments)

    runner = TorchExportRunner(
        ep, backend=_npu_backend(), fallback_device="cpu", compile_cache=False
    )
    try:
        out = runner.run(x)
        with torch.no_grad():
            ref = model(x)
        cos = torch.nn.functional.cosine_similarity(
            out.flatten().double(), ref.flatten().double(), dim=0
        ).item()
        assert cos >= 0.9999
        assert (out - ref).abs().max().item() <= 5e-3
    finally:
        runner.close()


def test_x_series_frontend_has_no_weight_file_or_qdq_paths():
    root = Path(__file__).resolve().parents[1]
    files = [
        root / "npux" / "frontend" / "torch_export.py",
        root / "npux" / "frontend" / "aten_lowering.py",
        root / "npux" / "benchmarks.py",
        root / "bench" / "bench_xpu_models.py",
    ]
    forbidden = (
        "weights.bin", "write_bytes", "write_text", "np.save", "save_graph",
        "weightpack", "qdq", "QDQ", "quant.",
    )
    for path in files:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{path.name} 含禁止的权重落盘/QDQ 路径: {token}"