"""PoC 测试：torch.export 图切分 → NPU 子图 + PyTorch 回退。"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from npux.frontend.torch_export import (  # noqa: E402
    TorchExportRunner,
    partition_exported,
    resolve_fallback_device,
)


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        y = self.fc2(h)
        s = torch.special.i1(x).mean(dim=-1, keepdim=True)
        return y + s


def _export_tiny():
    torch.manual_seed(7)
    model = TinyNet().eval()
    x = torch.randn(2, 8)
    ep = torch.export.export(model, (x,))
    return model, x, ep


def test_from_module_cleans_dynamo_export_globals():
    """Z18：torch.export 注入的 __compiled_fn_* 全局不能滞留（否则持有整份权重）。"""
    import torch._dynamo.functional_export as fe

    model = TinyNet().eval()
    x = torch.randn(2, 8)
    before = set(vars(fe))
    runner = TorchExportRunner.from_module(
        model, (x,), backend=_DummyBackend(), fallback_device="cpu")
    try:
        leaked = [k for k in vars(fe)
                  if k not in before and k.startswith("__compiled_fn_")]
        assert leaked == []
        assert runner.plan.segments
    finally:
        runner.close()


def test_partition_torch_export_plan_keeps_weights_in_memory():
    _, _, ep = _export_tiny()
    plan = partition_exported(ep, backend=_DummyBackend())

    assert [s.kind for s in plan.segments] == ["npu", "fallback", "npu"]
    s0, sf, s1 = plan.segments
    assert s0.ir_ops == ["Gemm", "Relu", "Gemm"]
    # mean 的输出是 (2,1)，bias 是 (2,4)：显式 Expand 之后再做 Add（IR 隐式广播不可靠）
    assert s1.ir_ops == ["ReduceMean", "Expand", "Add"]
    assert sf.node_names == ["special_i1"]
    assert "special_i1" in sf.fallback_reasons["special_i1"]
    assert plan.fallback_nodes == ["special_i1"]
    assert plan.npu_nodes == ["linear", "relu", "linear_1", "mean", "add"]
    assert s0.inputs == ["x"] and s0.outputs == ["linear_1"]
    assert s1.inputs == ["special_i1", "linear_1"] and s1.outputs == ["add"]

    # 权重直接来自 state_dict，只保存在 NPUX IR 的内存 dict 中，不写盘。
    total_w = sum(int(v.nbytes) for v in s0.graph.weights.values())
    total_sd = sum(t.numel() * t.element_size() for t in ep.state_dict.values())
    assert total_w == total_sd
    assert total_w > 0
    assert all(isinstance(v, np.ndarray) for v in s0.graph.weights.values())
    # 第二段只有 Expand 的目标 shape 这一个 inline 常量，没有模型权重
    assert set(s1.graph.weights) == {"add__c0_bcs"}
    assert s1.graph.weights["add__c0_bcs"].tolist() == [2, 4]


class _DummyBackend:
    """让切分测试不依赖本机 NPU 驱动，只按真实能力表判断。"""

    def __init__(self):
        from npux.backends.npu import NpuBackend

        self._real = NpuBackend()

    def supports(self, op):
        return self._real.supports(op)


class _ChunkFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 32)
        self.fc2 = nn.Linear(16, 8)

    def forward(self, x):
        p = self.fc1(x)
        val, gate = p.chunk(2, dim=-1)
        return self.fc2(val * torch.nn.functional.gelu(gate))


def test_linear_chunk_does_not_export_projection_as_graph_output():
    """线性输出后直接 chunk 时，投影结果只供切片消费，不应成为段输出。

    否则 LN+FFN 超级内核会被 ``p in out_names`` 挡住，融合退化为拆开的
    LayerNorm + GEGLU + 两次线性（1080 单步 32s 退化到 45s 的根因）。
    """
    model = _ChunkFFN().eval()
    x = torch.randn(1, 7, 8)
    ep = torch.export.export(model, (x,))
    plan = partition_exported(ep, backend=_DummyBackend())
    npu_segs = [s for s in plan.segments if s.kind == "npu"]
    assert len(npu_segs) == 1
    seg = npu_segs[0]
    assert len(seg.outputs) == 1
    assert [o.name for o in seg.graph.outputs] == seg.outputs


def test_hybrid_runner_cpu_fallback_matches_torch():
    from npux.backends.npu import NpuBackend

    backend = NpuBackend()
    if not backend.available():
        pytest.skip(f"NPU 不可用：{backend._err}")

    model, x, _ = _export_tiny()
    runner = TorchExportRunner.from_module(model, (x,), backend=backend,
                                           fallback_device="cpu")
    try:
        runner.compile()
        out = runner.run(x)
        out2 = runner.run(x)
        with torch.no_grad():
            ref = model(x)

        assert out.device.type == "cpu"
        assert tuple(out.shape) == (2, 4)
        assert [t["kind"] for t in runner.last_trace] == ["npu", "fallback", "npu"]
        assert runner.last_trace[1]["device"] == "cpu"
        assert runner.last_trace[1]["nodes"] == ["special_i1"]
        assert set(runner.compile_ms) == {0, 2}
        assert runner.blob_bytes[0] and runner.blob_bytes[2]

        diff = (out - ref).abs().max().item()
        assert diff <= 1e-3
        cos = torch.nn.functional.cosine_similarity(
            out.flatten().double(), ref.flatten().double(), dim=0
        ).item()
        assert cos >= 0.99999
        assert (out2 - out).abs().max().item() <= 1e-6
    finally:
        runner.close()


def test_resolve_fallback_device_cpu_explicit():
    dev = resolve_fallback_device("cpu")
    assert dev.type == "cpu"
    with pytest.raises(Exception):
        resolve_fallback_device("not-a-device")