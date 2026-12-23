"""Z24-1：动态 shape / SymInt 与数据依赖动态输出的显式边界回归（无需 NPU 内核）。"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class _DynMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        return self.fc(x)


def test_dynamic_shapes_explicit_boundary():
    from npux.frontend.torch_export import TorchExportError, TorchExportRunner

    torch.manual_seed(2801)
    mod = _DynMLP().eval()
    x2 = torch.randn(2, 8)
    ds = {"x": {0: torch.export.Dim("batch")}}

    runner = TorchExportRunner.from_module(
        mod, (x2,), zero_compile=True, strict=False, dynamic_shapes=ds
    )
    try:
        assert runner.degraded is True
        assert runner.degrade_reason.startswith("dynamic_shape_unsupported:")
        assert "zero_unsupported_boundaries.md" in runner.degrade_reason
        x4 = torch.randn(4, 8)
        with torch.no_grad():
            assert torch.equal(runner.run(x4), mod(x4))
    finally:
        runner.close()

    with pytest.raises(TorchExportError, match="dynamic_shape_unsupported:"):
        TorchExportRunner.from_module(
            mod, (x2,), zero_compile=True, strict=True, dynamic_shapes=ds
        )


def test_dynamic_output_nonzero_explicit_boundary():
    from bench.zero_coverage_corpus import get_cases
    from npux.frontend.torch_export import TorchExportError, TorchExportRunner

    case = get_cases(ids=["t2_dynamic_nonzero"])[0]
    mod, args = case.builder()
    mod.eval()

    runner = TorchExportRunner.from_module(mod, args, zero_compile=True, strict=False)
    try:
        assert runner.degraded is True
        assert runner.degrade_reason.startswith("dynamic_output:")
        assert "zero_unsupported_boundaries.md" in runner.degrade_reason
        with torch.no_grad():
            out = runner.run(*args)
            ref = mod(*args)
        assert torch.equal(out, ref)
    finally:
        runner.close()

    with pytest.raises(TorchExportError, match="dynamic_output:"):
        TorchExportRunner.from_module(mod, args, zero_compile=True, strict=True)