"""X17：真实第三方模型（torchvision / transformers）整网全 NPU 的数值对拍。

这些模型不是我们写的，而是线上真在跑的：ResNet18、MobileNetV3-Small、BERT（transformers）。
断言只有两条：整张图 0 个节点回退 + 整网输出与 eager 对齐。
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


def _randomize(module, scale: float = 0.05):
    """未训练模型默认权重会让输出塌到 1e-9，这里重填成正常量级。"""
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.running_mean.normal_(0.0, 0.1)
                m.running_var.fill_(1.0)
                if m.weight is not None:
                    m.weight.normal_(1.0, 0.05)
                if m.bias is not None:
                    m.bias.normal_(0.0, 0.05)
            elif getattr(m, "weight", None) is not None and m.weight.is_floating_point():
                m.weight.normal_(0.0, scale)
                if getattr(m, "bias", None) is not None:
                    m.bias.normal_(0.0, scale)
    return module


def _run(module, args, *, cos_min=0.9999, tol=1e-2):
    backend = _require_npu()
    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(module, args, backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert len(runner.plan.segments) == 1, [s.kind for s in runner.plan.segments]
        out = runner.run(*args)
        assert out.shape == ref.shape, (out.shape, ref.shape)
        c = _cos(out, ref)
        assert c >= cos_min, f"cos={c:.7f}"
        maxabs = float((out.float() - ref.float()).abs().max())
        rel = maxabs / max(float(ref.abs().max()), 1e-6)
        assert maxabs <= tol or rel <= tol, f"maxabs={maxabs:.3e} rel={rel:.3e}"
    finally:
        runner.close()


def test_torchvision_resnet18_all_npu():
    import torchvision

    torch.manual_seed(0)
    module = _randomize(torchvision.models.resnet18(weights=None).eval())
    _run(module, (torch.randn(1, 3, 64, 64),))


def test_torchvision_mobilenet_v3_small_all_npu():
    import torchvision

    torch.manual_seed(0)
    module = _randomize(torchvision.models.mobilenet_v3_small(weights=None).eval())
    _run(module, (torch.randn(1, 3, 64, 64),))


def test_transformers_bert_tiny_all_npu():
    from transformers import BertConfig, BertModel

    class Wrap(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.m = model

        def forward(self, ids):
            return self.m(input_ids=ids).last_hidden_state

    cfg = BertConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        type_vocab_size=2,
    )
    torch.manual_seed(0)
    module = Wrap(BertModel(cfg)).eval()
    _run(module, (torch.randint(0, 128, (2, 16)),))


def test_inplace_alias_ops_lower():
    """X17 的原地变体（add_/relu_/hardswish_/dropout_）必须按 out-of-place 语义下沉。"""
    from npux.frontend import aten_lowering as al

    for key in ("add_.Tensor", "relu_.default", "hardswish_.default",
                "hardsigmoid_.default", "dropout_.default", "mul_.Tensor"):
        assert key in al._REGISTRY, key


def test_embedding_runtime_index_not_absorbed():
    """索引链只有字面量（lift_fresh_copy）才允许吸收；buffer/placeholder 扩出来的不能吸收。"""
    import torch.nn as nn

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 8)
            self.register_buffer("tt", torch.zeros(1, 4, dtype=torch.long), persistent=False)

        def forward(self, ids):
            return self.emb(ids) + self.emb(self.tt.expand(2, -1))

    _run(M().eval(), (torch.randint(0, 16, (2, 4)),), tol=2e-3)