"""X5：torch.compile backend="npux"、回退语义与 ComfyUI 通用子模块包装。"""

from __future__ import annotations

import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from npux.backends.npu import NpuBackend  # noqa: E402
from npux.benchmarks import ALL_BENCH_MODELS, bench_example_inputs  # noqa: E402
import npux.frontend.torch_compile_backend as tcb  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch._dynamo.reset()
    tcb.clear_compile_history()
    yield
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    r = tcb.last_runner()
    if r is not None:
        try:
            r.close()
        except Exception:
            pass
    tcb.clear_compile_history()


def _npu_backend():
    b = NpuBackend()
    if not b.available():
        pytest.skip(f"NPU 不可用：{b._err}")
    return b


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(
        a.detach().cpu().double().flatten(),
        b.detach().cpu().double().flatten(),
        dim=0,
    ).item()


class _TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        return torch.relu(self.fc(x))


class _CondNet(nn.Module):
    def forward(self, x):
        return torch.cond(x.sum() > 0, lambda t: t + 1.0, lambda t: t - 1.0, (x,))


class _BranchNet(nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return x * 2.0
        return x - 1.0


def test_backend_registration_and_tiny_models():
    _npu_backend()
    assert tcb.register_npux_backend() is True
    assert "npux" in torch._dynamo.list_backends()
    for name in ("TinyNet", "TinyDecoderBlock"):
        torch.manual_seed(0)
        model = ALL_BENCH_MODELS[name]().eval()
        x = bench_example_inputs(name)[0]
        tcb.clear_compile_history()
        cm = torch.compile(model, backend="npux")
        with torch.no_grad():
            ref = model(x)
            out1 = cm(x)
            out2 = cm(x)
        assert out1.shape == ref.shape == out2.shape
        assert _cos(out1, ref) >= 0.9999
        assert (out1.detach().cpu() - ref.detach().cpu()).abs().max().item() <= 5e-3
        assert (out1 - out2).abs().max().item() <= 1e-5
        # 第二次调用应命中 Dynamo 编译缓存，不重复调用 backend
        assert len(tcb.compile_history()) == 1
        s = tcb.last_compile_summary()
        assert s["status"] == "compiled"
        assert s["npu_nodes"] > 0
        assert s["weight_placeholders"] > 0
        assert s["user_placeholders"] == 1
        assert s["weight_host_view_bytes"] == s["weight_total_bytes"] > 0
        assert s["weight_host_copy_bytes_peak"] == 0
        assert s["disk_weight_bytes_written"] == 0
        assert s["weight_files_written"] == 0
        runner = tcb.last_runner()
        assert runner is not None
        assert any(t["kind"] == "npu" for t in runner.last_trace)


def test_backend_runtime_build_failure_falls_back_to_eager(monkeypatch):
    _npu_backend()
    torch.manual_seed(1)
    model = _TinyMLP().eval()
    x = torch.randn(2, 8)

    def boom(*args, **kwargs):
        raise RuntimeError("injected build failure")

    monkeypatch.setattr(tcb, "_build_runtime_runner", boom)
    tcb.clear_compile_history()
    cm = torch.compile(model, backend="npux")
    with torch.no_grad():
        out = cm(x)
        ref = model(x)
        out2 = cm(x)
    assert torch.equal(out, ref)
    assert torch.equal(out2, ref)
    assert len(tcb.compile_history()) == 1
    s = tcb.last_compile_summary()
    assert s["status"] == "fallback"
    assert "compile_failed: RuntimeError: injected build failure" in s["reason"]


def test_backend_npu_unavailable_falls_back_to_eager(monkeypatch):
    monkeypatch.setattr(NpuBackend, "available", lambda self: False)
    torch.manual_seed(2)
    model = _TinyMLP().eval()
    x = torch.randn(2, 8)
    tcb.clear_compile_history()
    cm = torch.compile(model, backend="npux")
    with torch.no_grad():
        out = cm(x)
        ref = model(x)
    assert torch.equal(out, ref)
    s = tcb.last_compile_summary()
    assert s["status"] == "fallback"
    assert s["reason"].startswith("npu_unavailable")


def test_backend_control_flow_and_graph_break():
    _npu_backend()
    torch.manual_seed(3)
    x = torch.randn(2, 8)
    pos = torch.abs(x) + 1.0
    neg = -torch.abs(x) - 1.0

    cond = _CondNet().eval()
    tcb.clear_compile_history()
    cm_cond = torch.compile(cond, backend="npux")
    with torch.no_grad():
        assert torch.equal(cm_cond(pos), cond(pos))
        assert torch.equal(cm_cond(neg), cond(neg))
    s = tcb.last_compile_summary()
    assert s["status"] == "fallback"
    assert s["eager_fallback"] is True
    assert s["reason"].startswith("control_flow:")
    assert len(tcb.compile_history()) == 1

    branch = _BranchNet().eval()
    tcb.clear_compile_history()
    cm_branch = torch.compile(branch, backend="npux")
    with torch.no_grad():
        out_pos = cm_branch(pos)
        out_neg = cm_branch(neg)
        ref_pos = branch(pos)
        ref_neg = branch(neg)
    assert torch.allclose(out_pos, ref_pos, atol=5e-3)
    assert torch.allclose(out_neg, ref_neg, atol=5e-3)


def test_generic_submodule_wrapper_and_comfy_node():
    _npu_backend()
    plugin_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "comfy_plugin", "ComfyUI-NPUX")
    )
    if plugin_dir not in sys.path:
        sys.path.insert(0, plugin_dir)
    import npux_generic_torch as ngt

    class _ImageFilter(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, x):
            return torch.relu(self.conv(x))

    torch.manual_seed(4)
    model = _ImageFilter().eval()
    ex = torch.randn(1, 3, 16, 16)
    runner = ngt.wrap_torch_submodule(
        model, (ex,), method="export_runner", fallback_device="cpu"
    )
    try:
        with torch.no_grad():
            out = ngt.run_submodule_handle(runner, ex)
            ref = model(ex)
        assert _cos(out, ref) >= 0.9999
        assert (out.detach().cpu() - ref).abs().max().item() <= 5e-3
        info = runner.summary()
        assert info["npu_nodes"] >= 1
        assert info["disk_weight_bytes_written"] == 0
        assert info["weight_host_view_bytes"] == info["weight_total_bytes"]
    finally:
        runner.close()

    ngt.clear_generic_cache()
    ngt.register_torch_submodule("test_filter", model, (ex,))
    node = ngt.NPUXGenericTorchRunner()
    img = torch.rand(1, 16, 16, 3)
    out_img, status = node.run(
        module_name="test_filter",
        fallback_device="cpu",
        method="export_runner",
        image=img,
    )
    with torch.no_grad():
        expected = model(img.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)
    assert out_img.shape == img.shape
    assert _cos(out_img, expected) >= 0.9999
    assert (out_img - expected).abs().max().item() <= 5e-3
    st = json.loads(status)
    assert st["module"] == "test_filter"
    assert st["npu_nodes"] >= 1
    assert st["disk_weight_bytes_written"] == 0
    ngt.clear_generic_cache()
    ngt.unregister_torch_submodule("test_filter")

    tcb.clear_compile_history()
    compiled = ngt.wrap_torch_submodule(
        model, (ex,), method="torch_compile", fallback_device="cpu"
    )
    with torch.no_grad():
        out2 = ngt.run_submodule_handle(compiled, ex)
        ref2 = model(ex)
    assert _cos(out2, ref2) >= 0.9999
    assert (out2.detach().cpu() - ref2).abs().max().item() <= 5e-3