"""X22：运行时整数索引下沉（index_select / index.Tensor 两索引 / 整数中间索引链）。

背景：X21 把「运行时整数索引不下沉」做成了显式诊断（索引静态求值失败就回退，
并写进 plan.runtime_index_fallbacks / summary()）。X22 微图实测：
- i32 Parameter、int32 的 Add 中间张量、ArgMax/TopK 的整数输出，在 f16 档都能
  通过 vpux Gather 的索引端口（整图精度统一只动浮点/bool，整数端口保得住）。
于是把两条 lowering 真正打通：
- ``index_select``：运行期索引 Cast 到 i32 后直接 ``Gather(axis=dim)``；
- ``index.Tensor``：1 个索引走 ``Gather(axis=0)``（任意秩输入）；2D 输入的两个满秩
  索引在设备上算 ``lin = i0 * n1 + i1``（Cast → Mul → Expand → Add）再 Gather；
- 整数索引链上的标量常量（如 ``idx + 1`` 的 1）必须是 i32 常量（``_operand`` 的
  ``int_mode`` 分支），否则 vpux 报 ``Add(i32, f16) element type 不一致``；
- 仍不支持的「多索引 + 运行期」形态（3D 输入两索引、3 个索引张量）保留显式诊断。
"""

from __future__ import annotations

import sys
from pathlib import Path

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


class _IdxSelDim0(torch.nn.Module):
    def forward(self, x, idx):
        return torch.index_select(x, 0, idx)


class _IdxSelDim1(torch.nn.Module):
    def forward(self, x, idx):
        return torch.index_select(x, 1, idx)


class _Idx1D(torch.nn.Module):
    def forward(self, x, idx):
        return x[idx]


class _IdxPair(torch.nn.Module):
    def forward(self, x, i0, i1):
        return x[i0, i1]


class _IdxPairBroadcast(torch.nn.Module):
    def forward(self, x, i0, i1):
        return x[i0.unsqueeze(1), i1.unsqueeze(0)]


class _IdxMixedConst(torch.nn.Module):
    def forward(self, x, i0):
        return x[i0, 2]


class _IdxSameTwice(torch.nn.Module):
    def forward(self, x, i0):
        return x[i0, i0]


class _IdxAddChain(torch.nn.Module):
    def forward(self, x, idx):
        return torch.index_select(x, 0, idx + 1)


def _runtime_cases():
    torch.manual_seed(0)
    x = torch.randn(8, 8)
    x3 = torch.randn(6, 5, 4)
    return [
        ("index_select_dim0", _IdxSelDim0().eval(),
         (x, torch.tensor([7, 0, 2], dtype=torch.long))),
        ("index_select_dim1", _IdxSelDim1().eval(),
         (x, torch.tensor([3, 1], dtype=torch.long))),
        ("x[idx]_1d", _Idx1D().eval(),
         (x, torch.tensor([1, 3, 5], dtype=torch.long))),
        ("x[idx]_2d_index", _Idx1D().eval(),
         (x, torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.long))),
        ("x[idx]_3d_input", _Idx1D().eval(),
         (x3, torch.tensor([2, 0, 4], dtype=torch.long))),
        ("x[i0,i1]", _IdxPair().eval(),
         (x, torch.tensor([1, 2, 3], dtype=torch.long),
          torch.tensor([4, 5, 6], dtype=torch.long))),
        ("x[i0[:,None],i1[None,:]]", _IdxPairBroadcast().eval(),
         (x, torch.tensor([1, 2, 3], dtype=torch.long),
          torch.tensor([4, 5, 6, 7], dtype=torch.long))),
        ("x[i0,const]", _IdxMixedConst().eval(),
         (x, torch.tensor([1, 2, 3], dtype=torch.long))),
        ("x[i0,i0]", _IdxSameTwice().eval(),
         (x, torch.tensor([1, 2, 3], dtype=torch.long))),
        ("index_select(idx+1)", _IdxAddChain().eval(),
         (x, torch.tensor([1, 3, 5], dtype=torch.long))),
    ]


@pytest.mark.parametrize("tag", [c[0] for c in _runtime_cases()])
def test_runtime_index_lowers_all_npu(tag):
    """运行时整数索引：0 回退、全部 NPU 段、无编译错误、数值达标。"""
    backend = _require_npu()
    args = dict((c[0], c[2]) for c in _runtime_cases())[tag]
    module = dict((c[0], c[1]) for c in _runtime_cases())[tag]

    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(
        module, args, backend=backend, dtype="float16", fallback_device="cpu"
    )
    try:
        runner.compile()
        assert not runner.plan.fallback_nodes, (tag, runner.plan.fallback_nodes)
        assert not runner.compile_errors, (tag, runner.compile_errors)
        segs = runner.plan.segments
        assert segs and all(s.kind == "npu" for s in segs), (tag, [s.kind for s in segs])
        out = runner.run(*args)
    finally:
        runner.close()
    assert tuple(out.shape) == tuple(ref.shape), tag
    assert _cos(out, ref) >= 0.9999, tag
    assert float((out.float() - ref.float()).abs().max()) <= 5e-3, tag


def test_runtime_index_remaining_form_diagnostic():
    """仍不支持的「多索引 + 运行期」形态：保留显式诊断，可从 plan 直接捞出。"""
    class ThreeD(torch.nn.Module):
        def forward(self, x, i0, i1):
            return x[i0, i1]

    class ThreeIdx(torch.nn.Module):
        def forward(self, x, i0, i1, i2):
            return x[i0, i1, i2]

    x3 = torch.randn(5, 4, 3)
    ep = torch.export.export(
        ThreeD().eval(),
        (x3, torch.tensor([1, 2], dtype=torch.long), torch.tensor([3, 1], dtype=torch.long)),
    )
    plan = partition_exported(ep)
    assert "index" in plan.fallback_nodes
    why = plan.runtime_index_fallbacks["index"]
    assert why.startswith("unsupported_lowering: 运行时整数索引不下沉")
    assert "3D" in why
    assert "运行时整数索引不下沉" in plan.describe()

    ep2 = torch.export.export(
        ThreeIdx().eval(),
        (x3, torch.tensor([1, 2], dtype=torch.long), torch.tensor([3, 1], dtype=torch.long),
         torch.tensor([0, 2], dtype=torch.long)),
    )
    plan2 = partition_exported(ep2)
    assert "index" in plan2.fallback_nodes
    assert "多索引形态" in plan2.runtime_index_fallbacks["index"]


def test_runtime_index_diagnostic_in_summary():
    """runner.summary() 里仍能看到诊断（未下沉形态）+ 段级 fallback_reasons。"""
    backend = _require_npu()

    class ThreeD(torch.nn.Module):
        def forward(self, x, i0, i1):
            return x[i0, i1]

    torch.manual_seed(0)
    args = (torch.randn(5, 4, 3), torch.tensor([1, 2], dtype=torch.long),
            torch.tensor([3, 1], dtype=torch.long))
    model = ThreeD().eval()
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
    assert "index" in s["runtime_index_fallbacks"]
    assert "运行时整数索引不下沉" in s["runtime_index_fallbacks"]["index"]
    fb_segs = [seg for seg in s["segments"] if seg["kind"] == "fallback"]
    assert fb_segs and "index" in fb_segs[0]["fallback_reasons"]
    assert float((out.float() - ref.float()).abs().max()) == 0.0


def test_runtime_index_summary_clean_after_lowering():
    """已下沉的运行时索引（index_select）：summary 里不再出现运行时索引回退。"""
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
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, runner.compile_errors
        out = runner.run(*args)
        with torch.no_grad():
            ref = model(*args)
        s = runner.summary()
    finally:
        runner.close()
    assert s["runtime_index_fallbacks"] == {}
    assert _cos(out, ref) >= 0.9999