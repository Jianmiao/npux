"""X21：decoder 类架构（Llama/Qwen2/Qwen3/Mistral/OPT/BartDecoder + KV cache 形态）与显式诊断。

分工：
- 大部分用例是「整网级」：复用 ``bench/x21_decoder_sweep.py`` 的构造器，断言 0 回退、
  单段全 NPU、compile_errors 为空、cos/maxabs 达标；
- ``test_emit_neg_from_slice_uses_subtract`` 守住 vpux UnrollPermuteDMA 失败的绕行：
  Slice 之后接 Neg 必须落成 Subtract(0, x) 而不是 Multiply(-1)；
- ``test_runtime_index_diagnostic_*`` 守住「运行时整数索引不下沉」的显式诊断。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def _build_case(name: str):
    """直接复用 bench/x21_decoder_sweep.py 的用例构造器，避免两边定义漂移。"""
    import importlib.util

    path = ROOT / "bench" / "x21_decoder_sweep.py"
    spec = importlib.util.spec_from_file_location("x21_decoder_sweep", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.build_cases())[name]()


DECODER_CASES = [
    "llama_l1", "llama_l2", "llama_kv_decode", "bart_decoder",
    "qwen2_l1", "qwen3_l1", "mistral_l1", "opt_l1",
]


@pytest.mark.parametrize("name", DECODER_CASES)
def test_decoder_case_all_npu(name: str):
    backend = _require_npu()
    torch.manual_seed(0)
    module, args = _build_case(name)
    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(
        module, args, backend=backend, dtype="float16", fallback_device="cpu"
    )
    try:
        runner.compile()
        assert not runner.degraded
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, {
            k: v.splitlines()[0] for k, v in runner.compile_errors.items()
        }
        assert len(runner.plan.segments) == 1, [s.kind for s in runner.plan.segments]
        out = runner.run(*args)
    finally:
        runner.close()
    assert out.shape == ref.shape, (out.shape, ref.shape)
    cos = _cos(out, ref)
    maxabs = float((out.float() - ref.float()).abs().max())
    scale = max(float(ref.abs().max()), 1e-6)
    assert cos >= 0.9999, cos
    assert maxabs <= 1e-2 or maxabs / scale <= 1e-2, (maxabs, scale)


def test_emit_neg_from_slice_uses_subtract():
    """X21：Slice → Neg 必须落成 Subtract(0, x)。

    vpux 的 UnrollPermuteDMA 会把别处「Transpose→Slice→Multiply(-1 标量)→Concat」
    并成一个 permute DMA 后报 ``merged sub output shape [8, 16] is not equal to 3``
    编译失败（Llama GQA num_key_value_heads=2 时触发）。绕行写法是 Subtract(0, x)：
    这里直接看导出的 IR XML 里的层类型，防止以后有人改回 Multiply(-1)。
    """
    from npux.frontend.ir_export import export_ir
    from npux.ir import GraphBuilder

    gb = GraphBuilder("neg_after_slice")
    gb.add_input("x", (1, 2, 8, 16), "float32")
    for k, arr in (("st", [8]), ("en", [16]), ("ax", [3]), ("sp", [1])):
        gb.add_weight(f"s_{k}", np.asarray(arr, dtype=np.int64))
    gb.add_op("Slice", ["x", "s_st", "s_en", "s_ax", "s_sp"], ["s"], name="s",
              starts=[8], ends=[16], axes=[3], steps=[1])
    gb.set_shape("s", (1, 2, 8, 8), "float32")
    gb.add_op("Neg", ["s"], ["y"], name="y")
    gb.set_shape("y", (1, 2, 8, 8), "float32")
    gb.add_output("y", (1, 2, 8, 8), "float32")

    xml, _ = export_ir(gb.build(), weight_dtype="float16")
    if isinstance(xml, (bytes, bytearray)):
        xml = xml.decode("utf-8", "ignore")
    assert 'type="Subtract"' in xml
    assert 'type="Multiply"' not in xml


def test_diff_and_trig_lowering_all_npu():
    """X21 新增的 diff 与 sin/cos 多项式 lowering：整网 0 回退且数值达标。"""
    backend = _require_npu()

    class DiffM(torch.nn.Module):
        def forward(self, x):
            return torch.diff(x, prepend=x[:, :1] - 1.0)

    class TrigM(torch.nn.Module):
        def forward(self, x):
            return torch.sin(x) + torch.cos(x)

    torch.manual_seed(0)
    cases = [
        ("diff", DiffM().eval(), (torch.randn(1, 8),), 2e-3),
        ("sin_cos", TrigM().eval(), (torch.linspace(-8, 8, 33).reshape(1, 33),), 5e-3),
    ]
    for tag, module, args, tol in cases:
        with torch.no_grad():
            ref = module(*args)
        runner = TorchExportRunner.from_module(
            module, args, backend=backend, dtype="float16", fallback_device="cpu"
        )
        try:
            runner.compile()
            assert not runner.plan.fallback_nodes, (tag, runner.plan.fallback_nodes)
            assert not runner.compile_errors, (tag, runner.compile_errors)
            assert len(runner.plan.segments) == 1, (tag, [s.kind for s in runner.plan.segments])
            out = runner.run(*args)
        finally:
            runner.close()
        assert _cos(out, ref) >= 0.9999, tag
        assert float((out.float() - ref.float()).abs().max()) <= tol, tag


def _runtime_index_partition():
    class IdxSel(torch.nn.Module):
        def forward(self, x, idx):
            return torch.index_select(x, 1, idx)

    class IdxT(torch.nn.Module):
        def forward(self, x, i0, i1):
            return x[i0, i1]

    sel = torch.export.export(
        IdxSel().eval(), (torch.randn(2, 8), torch.tensor([3, 1], dtype=torch.long))
    )
    idx = torch.export.export(
        IdxT().eval(),
        (torch.randn(8, 8), torch.tensor([1, 2], dtype=torch.long),
         torch.tensor([3, 4], dtype=torch.long)),
    )
    return partition_exported(sel), partition_exported(idx)


def test_runtime_index_diagnostic_explicit_reason():
    """运行时整数索引不下沉：回退原因必须带统一前缀 + 说明，并能从 plan 直接捞出。"""
    plan_sel, plan_idx = _runtime_index_partition()
    for plan, node, op_name in ((plan_sel, "index_select", "index_select"),
                                (plan_idx, "index", "index.Tensor")):
        assert node in plan.fallback_nodes
        why = plan.runtime_index_fallbacks[node]
        assert why.startswith("unsupported_lowering: 运行时整数索引不下沉")
        assert op_name in why and "f16" in why
        assert node in plan.describe()
        assert "运行时整数索引不下沉" in plan.describe()


def test_runtime_index_diagnostic_in_summary():
    """runner.summary() 里也能看到这条诊断（不再静默回退）。"""
    backend = _require_npu()

    class IdxSel(torch.nn.Module):
        def forward(self, x, idx):
            return torch.index_select(x, 1, idx)

    torch.manual_seed(0)
    args = (torch.randn(2, 8), torch.tensor([3, 1], dtype=torch.long))
    model = IdxSel().eval()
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
    assert "index_select" in s["runtime_index_fallbacks"]
    assert "运行时整数索引不下沉" in s["runtime_index_fallbacks"]["index_select"]
    fb_segs = [seg for seg in s["segments"] if seg["kind"] == "fallback"]
    assert fb_segs and "index_select" in fb_segs[0]["fallback_reasons"]
    assert float((out.float() - ref.float()).abs().max()) == 0.0