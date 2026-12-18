"""X20：六架构族扫描（roberta / t5_encoder / whisper_encoder / swin_tiny / convnext / mobilenet）。

X20 的目标不再是「再加一个模型」，而是拿架构差异大的六族做一次压力扫，把前端里
只在特定结构上才暴露的坑挖出来。这一轮挖到的都是真 bug，不是缺 lowering：

- `_add_slice_op` 默认把输出落成节点名，一次发多个 Slice 就重名（whisper 的 conv1d
  一次三个），vpux 反序列化报 "Attempt to access node N that not in graph"；
- conv1d 的 im2col MatMul 维度本来就不成立（`(N,C·k,n_win)@(C·k,out_ch)`），此前没有
  真实模型走过 conv1d 所以一直潜伏；
- 位置 id / 索引链必须整条走浮点，只在 Gather/Embedding 消费端补 `Cast to=6`；
- `_const` 实际写入精度（int64 降 i32）必须与端口声明一致；
- `_assert_tensor_metadata` 断言节点会让上游被误判成段输出（T5 多出 10 个 Result）；
- vpux 会把 `Convert(f32→i32→f32)` 优化成恒等，`to(long)` 必须用 `x − fmod(x,1)` 真截断。

断言口径：除 `t5_encoder`（vpux 编译器限制，见 `docs/x20_arch_sweep_2026-12-18.md`）外，
全部 0 回退、单段全 NPU、compile_errors 为空、cos/maxabs 达标。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.torch_export import TorchExportRunner  # noqa: E402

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
    """直接复用 bench/x20_arch_sweep.py 的用例构造器，避免两边定义漂移。"""
    import importlib.util

    path = ROOT / "bench" / "x20_arch_sweep.py"
    spec = importlib.util.spec_from_file_location("x20_arch_sweep", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.build_cases())[name]()


def _run_case(name: str, *, cos_min=0.9999):
    backend = _require_npu()
    module, args = _build_case(name)
    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(
        module, args, backend=backend, dtype="float16", fallback_device="cpu"
    )
    try:
        runner.compile()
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
    assert cos >= cos_min, cos
    assert maxabs <= 1e-2 or maxabs / scale <= 1e-2, (maxabs, scale)


def test_whisper_encoder_all_npu():
    """conv1d 路径：三个同名 Slice + im2col 维度，X20 之前一编就崩。"""
    _run_case("whisper_encoder")


def test_swin_tiny_all_npu():
    """单索引张量 Gather（bias_table[view]）+ adaptive_avg_pool1d。"""
    _run_case("swin_tiny")


def test_conv1d_ir_layer_names_unique():
    """一次 lowering 发多个 Slice 时层名必须唯一（vpux 反序列化按名字找节点）。"""
    from npux.frontend import aten_lowering
    from npux.frontend.torch_export import _collect_placeholders
    import torch.export as tex

    class _M(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.conv1d(x, torch.ones(3, 4, 3), padding=1)

    x = torch.randn(1, 4, 16)
    ep = tex.export(_M().eval(), (x,), strict=False)
    ph = _collect_placeholders(ep, with_stats=True)[2]
    seen = []
    for node in list(ep.graph.nodes):
        try:
            low = aten_lowering.lower_aten(node, ph)
        except Exception:
            continue
        for op in low.ops:
            seen.extend(op.outputs)
    assert len(seen) == len(set(seen)), [n for n in seen if seen.count(n) > 1]


def test_float_to_int_is_real_truncation():
    """`to(long)` 必须是真截断：vpux 会把 Convert 往返折成恒等，只能用 Mod/Sub 实现。"""
    from npux.frontend import aten_lowering
    from npux.frontend.torch_export import _collect_placeholders
    import torch.export as tex

    class _M(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.int64).to(torch.float32)

    x = torch.randn(2, 4)
    ep = tex.export(_M().eval(), (x,), strict=False)
    ph = _collect_placeholders(ep, with_stats=True)[2]
    ops = []
    for node in list(ep.graph.nodes):
        try:
            low = aten_lowering.lower_aten(node, ph)
        except Exception:
            continue
        ops.extend(op.ir_type for op in low.ops)
    # 截断本身走 Mod/Sub；回程端口类型转换仍会有 Cast，但值已经被截断。
    assert "Mod" in ops and "Sub" in ops, ops