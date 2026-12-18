"""X19：跨架构族摸底（token_type / distilbert / GPT-2 / ViT）。

X17/X18 只压 BERT 主干。这里换四个架构族，各自带来不同的前端边角：

- ``bert_token_type``：token_type_ids 双 embedding 相加；
- ``distilbert_mask``：没有 token_type、LayerNorm 位置不同；
- ``gpt2_causal``：Conv1D 转置权重 + ``past_key_values`` 空张量参与 Concat + 因果掩码；
- ``vit_tiny``：stride=patch 的 patch embedding Conv2d + cls/pos 可学习 embedding + Concat。

断言口径与 X17/X18 一致：0 回退、单段全 NPU、compile_errors 为空、cos/maxabs 达标。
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


def _init(module, scale: float = 0.05) -> None:
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0.0, scale)


def _run(module, args, *, seed: int = 0, tol: float = 1e-2):
    backend = _require_npu()
    torch.manual_seed(seed)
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
    assert cos >= 0.9999, cos
    assert maxabs <= tol or maxabs / scale <= tol, (maxabs, scale)
    return out, ref


def _bert_token_type():
    from transformers import BertConfig, BertModel

    cfg = BertConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=128, max_position_embeddings=64, type_vocab_size=2,
    )
    model = BertModel(cfg)
    _init(model)
    with torch.no_grad():
        model.embeddings.word_embeddings.weight.normal_(0.0, 1.0)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids, tt):
            return self.m(input_ids=ids, token_type_ids=tt).last_hidden_state

    return Wrap(model).eval()


def _distilbert():
    from transformers import DistilBertConfig, DistilBertModel

    cfg = DistilBertConfig(
        vocab_size=128, dim=64, n_layers=2, n_heads=4, hidden_dim=128,
        max_position_embeddings=64,
    )
    model = DistilBertModel(cfg)
    _init(model)
    with torch.no_grad():
        model.embeddings.word_embeddings.weight.normal_(0.0, 1.0)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids, am):
            return self.m(input_ids=ids, attention_mask=am).last_hidden_state

    return Wrap(model).eval()


def _gpt2():
    from transformers import GPT2Config, GPT2Model

    cfg = GPT2Config(vocab_size=128, n_positions=64, n_embd=64, n_layer=2, n_head=4)
    model = GPT2Model(cfg)
    _init(model)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids):
            return self.m(input_ids=ids).last_hidden_state

    return Wrap(model).eval()


def _vit():
    from transformers import ViTConfig, ViTModel

    cfg = ViTConfig(
        image_size=32, patch_size=8, num_channels=3, hidden_size=64,
        num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
    )
    model = ViTModel(cfg)
    _init(model)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, px):
            return self.m(pixel_values=px).last_hidden_state

    return Wrap(model).eval()


def test_bert_token_type_all_npu():
    ids = torch.randint(0, 128, (2, 16))
    tt = torch.zeros(2, 16, dtype=torch.long)
    tt[0, 8:] = 1
    _run(_bert_token_type(), (ids, tt))


def test_distilbert_mask_all_npu():
    ids = torch.randint(0, 128, (2, 16))
    am = torch.ones(2, 16, dtype=torch.long)
    am[1, 13:] = 0
    _run(_distilbert(), (ids, am))


def test_gpt2_causal_all_npu():
    ids = torch.randint(0, 128, (2, 16))
    out, _ref = _run(_gpt2(), (ids,))
    # 因果 + 位置相关：不允许整图被折成常量（首末位置输出必须不同）
    assert not torch.allclose(out[:, 0], out[:, 15])


def test_vit_tiny_all_npu():
    _run(_vit(), (torch.randn(1, 3, 32, 32),))


def test_x19_cat_drops_empty_const():
    """GPT-2 的 past_key_values 初值是 shape [0]，Concat 里必须当恒等项丢掉。"""
    from npux.frontend import aten_lowering as al

    class M(torch.nn.Module):
        def forward(self, x):
            empty = torch.empty(0, dtype=x.dtype)
            return torch.cat([empty, x], dim=0)

    ep = torch.export.export(M(), (torch.randn(4,),), strict=False)
    cat_node = next(
        n for n in ep.graph.nodes if str(n.target) == "aten.cat.default"
    )
    weights = {k: v.detach().cpu().numpy() for k, v in ep.constants.items()}
    low = al.lower_aten(cat_node, weights)
    assert all(o.ir_type != "Concat" for o in low.ops), [o.ir_type for o in low.ops]


def test_x19_eval_expand_minus_one():
    """`_eval_int_const` 要按 PyTorch 语义把 expand 的 -1 解释成保留原维度。"""
    from npux.frontend import aten_lowering as al

    class M(torch.nn.Module):
        def forward(self, x):
            idx = torch.arange(4).reshape(1, 4).expand(3, -1)
            return x[idx, idx]

    ep = torch.export.export(M(), (torch.randn(4, 4),), strict=False)
    weights = {k: v.detach().cpu().numpy() for k, v in ep.constants.items()}
    idx_node = next(n for n in ep.graph.nodes if "expand" in str(n.target))
    arr = al._eval_int_const(idx_node, weights)
    assert arr is not None and arr.shape == (3, 4), None if arr is None else arr.shape