"""X18：显式 padding attention_mask 的 bool 掩码链全 NPU 下沉。

X17 的 BERT 用例只喂 input_ids。真实推理会传 attention_mask，transformers 会多走
一条 `to(bool) → new_ones → ge(arange) → and → index → and → expand → sdpa` 的链，
其中 index 是 `mask[:, None, None, :]` 的导出形态（索引全是 arange 常量）。

断言：0 回退、单段全 NPU、编译 0 错误、数值与 eager 对齐，并且掩码真的起作用
（同批 id、mask 换成全 1 后输出必须明显不同）。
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


def _bert_with_mask():
    from transformers import BertConfig, BertModel

    cfg = BertConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        type_vocab_size=2,
    )
    model = BertModel(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05)
        model.embeddings.word_embeddings.weight.normal_(0.0, 1.0)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids, am):
            return self.m(input_ids=ids, attention_mask=am).last_hidden_state

    return Wrap(model).eval()


def _run_padding(am_builder, *, tol=1e-2):
    backend = _require_npu()
    torch.manual_seed(0)
    module = _bert_with_mask()
    ids = torch.randint(0, 128, (2, 16))
    am = torch.ones(2, 16, dtype=torch.long)
    am_builder(am)
    with torch.no_grad():
        ref = module(ids, am)
        ref_all = module(ids, torch.ones_like(am))
    runner = TorchExportRunner.from_module(
        module, (ids, am), backend=backend, dtype="float16", fallback_device="cpu"
    )
    try:
        runner.compile()
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, {
            k: v.splitlines()[0] for k, v in runner.compile_errors.items()
        }
        assert len(runner.plan.segments) == 1, [s.kind for s in runner.plan.segments]
        out = runner.run(ids, am)
    finally:
        runner.close()

    assert out.shape == ref.shape
    cos = _cos(out, ref)
    maxabs = float((out.float() - ref.float()).abs().max())
    ref_scale = max(float(ref.abs().max()), 1e-6)
    assert cos >= 0.9999, cos
    assert maxabs <= tol or maxabs / ref_scale <= tol, (maxabs, ref_scale)
    # 掩码不是摆设：全 1 与带 padding 的参考输出必须确实不同（量级交给下面的
    # masked_attention 单测来卡，那里掩码直接打在注意力分数上，效果最干净）
    effect = float((ref.float() - ref_all.float()).abs().max())
    assert effect > maxabs, (effect, maxabs)
    return out


def test_bert_right_padding_all_npu():
    _run_padding(lambda am: am[1, 1:].fill_(0))


def test_bert_left_padding_all_npu():
    _run_padding(lambda am: am[0, :9].fill_(0))


def test_masked_attention_unit_all_npu():
    import torch.nn.functional as F

    backend = _require_npu()

    class Attn(torch.nn.Module):
        def forward(self, q, k, v, am):
            m = torch.ones(1, 1, 16, 1, dtype=torch.bool) & am[:, None, None, :].to(torch.bool)
            m = m.expand(q.shape[0], 1, q.shape[2], k.shape[2])
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=0.25)

    module = Attn().eval()
    q = torch.randn(2, 4, 16, 16)
    k = torch.randn(2, 4, 16, 16)
    v = torch.randn(2, 4, 16, 16)
    am = torch.ones(2, 16, dtype=torch.long)
    am[1, 12:] = 0
    with torch.no_grad():
        ref = module(q, k, v, am)
        ref_all = module(q, k, v, torch.ones_like(am))
    runner = TorchExportRunner.from_module(
        module, (q, k, v, am), backend=backend, dtype="float16", fallback_device="cpu"
    )
    try:
        runner.compile()
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        assert not runner.compile_errors, {
            x: y.splitlines()[0] for x, y in runner.compile_errors.items()
        }
        assert len(runner.plan.segments) == 1, [s.kind for s in runner.plan.segments]
        out = runner.run(q, k, v, am)
    finally:
        runner.close()
    assert _cos(out, ref) >= 0.9999
    maxabs = float((out - ref).abs().max())
    assert maxabs <= 1e-2
    # 掩码直接作用在注意力分数上：去掉 padding 掩码后结果必须明显不同
    effect = float((ref - ref_all).abs().max())
    assert effect > 10 * maxabs, (effect, maxabs)


def test_x18_lowerings_registered():
    from npux.frontend import aten_lowering as al

    reg = al._REGISTRY
    for key in (
        "index.Tensor",
        "to.dtype_layout",
        "to.device",
        "new_ones.default",
        "__and__.Tensor",
        "and.Tensor",
    ):
        assert key in reg, key


def test_const_index_evaluator():
    """arange / unsqueeze / add / expand 这条索引链必须能在 lowering 期算成常量。"""
    from npux.frontend import aten_lowering as al

    class M(torch.nn.Module):
        def forward(self, x):
            idx0 = torch.arange(2).unsqueeze(1).unsqueeze(2).unsqueeze(3)
            idx1 = (torch.arange(4) + 0).unsqueeze(0).unsqueeze(1).unsqueeze(2)
            return x[idx0, idx1]

    ep = torch.export.export(M(), (torch.randn(2, 4),), strict=False)
    nodes = {n.name: n for n in ep.graph.nodes}
    weights = {k: v.detach().cpu().numpy() for k, v in ep.constants.items()}
    idx_node = next(n for n in ep.graph.nodes if str(n.target) == "aten.index.Tensor")
    idx_args = idx_node.args[1]
    vals = [al._eval_int_const(v, weights) for v in idx_args]
    assert all(v is not None for v in vals), vals
    assert vals[0].ravel().tolist() == [0, 1]
    assert vals[1].ravel().tolist() == [0, 1, 2, 3]
    assert nodes  # 保持引用，避免 lint 误判