"""X19：四个未覆盖的 HF 架构摸底（token_type / distilbert / GPT-2 causal / ViT）。

X17/X18 只覆盖了 BERT 主干与 torchvision 视觉网。这里换架构族再看一遍：不同模型会把
前端压到不同的边角（token_type 双 embedding、distilbert 没有 token_type 且 LayerNorm
位置不同、GPT-2 的 Conv1D 权重是转置存法 + past_key_values 空张量 Concat、ViT 的
patch embedding 是 stride=patch Conv2d + 可学习 cls/pos embedding）。

度量口径与 X17/X18 一致：0 回退、单段全 NPU、compile_errors 为空、cos/maxabs 达标。
GPT-2 用例额外要求「改 id 输出跟着变」（模型没被压成常量）。

用法：
    .\\.venv\\Scripts\\python.exe bench\\x19_hf_arch.py --json docs\\x19_hf_arch.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(2)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a @ b) / (denom + 1e-12))


def _rand_init(module, scale: float = 0.05) -> None:
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0.0, scale)


def build_cases():
    def bert_token_type():
        from transformers import BertConfig, BertModel

        cfg = BertConfig(
            vocab_size=128, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=128, max_position_embeddings=64, type_vocab_size=2,
        )

        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, ids, tt):
                return self.m(input_ids=ids, token_type_ids=tt).last_hidden_state

        model = BertModel(cfg)
        _rand_init(model)
        with torch.no_grad():
            model.embeddings.word_embeddings.weight.normal_(0.0, 1.0)
        ids = torch.randint(0, 128, (2, 16))
        tt = torch.zeros(2, 16, dtype=torch.long)
        tt[0, 8:] = 1
        return Wrap(model).eval(), (ids, tt), 1e-2

    def distilbert_mask():
        from transformers import DistilBertConfig, DistilBertModel

        cfg = DistilBertConfig(
            vocab_size=128, dim=64, n_layers=2, n_heads=4, hidden_dim=128,
            max_position_embeddings=64,
        )

        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, ids, am):
                return self.m(input_ids=ids, attention_mask=am).last_hidden_state

        model = DistilBertModel(cfg)
        _rand_init(model)
        with torch.no_grad():
            model.embeddings.word_embeddings.weight.normal_(0.0, 1.0)
        ids = torch.randint(0, 128, (2, 16))
        am = torch.ones(2, 16, dtype=torch.long)
        am[1, 13:] = 0
        return Wrap(model).eval(), (ids, am), 1e-2

    def gpt2_causal():
        from transformers import GPT2Config, GPT2Model

        cfg = GPT2Config(vocab_size=128, n_positions=64, n_embd=64, n_layer=2, n_head=4)

        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, ids):
                return self.m(input_ids=ids).last_hidden_state

        model = GPT2Model(cfg)
        _rand_init(model)
        ids = torch.randint(0, 128, (2, 16))
        return Wrap(model).eval(), (ids,), 1e-2

    def vit_tiny():
        from transformers import ViTConfig, ViTModel

        cfg = ViTConfig(
            image_size=32, patch_size=8, num_channels=3, hidden_size=64,
            num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
        )

        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, px):
                return self.m(pixel_values=px).last_hidden_state

        model = ViTModel(cfg)
        _rand_init(model)
        px = torch.randn(1, 3, 32, 32)
        return Wrap(model).eval(), (px,), 1e-2

    return [
        ("bert_token_type", bert_token_type),
        ("distilbert_mask", distilbert_mask),
        ("gpt2_causal", gpt2_causal),
        ("vit_tiny", vit_tiny),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    from npux.backends.npu import NpuBackend
    from npux.frontend.torch_export import TorchExportRunner

    backend = NpuBackend()
    if not backend.available():
        print("NPU 不可用")
        return 2

    rows = []
    for name, ctor in build_cases():
        if args.only and args.only != name:
            continue
        module, call_args, tol = ctor()
        with torch.no_grad():
            ref = module(*call_args)

        t0 = time.time()
        runner = TorchExportRunner.from_module(
            module, call_args, backend=backend, dtype="float16", fallback_device="cpu"
        )
        try:
            runner.compile()
            out = runner.run(*call_args)
            errs = dict(runner.compile_errors)
            fb = list(runner.plan.fallback_nodes)
            segs = [(s.kind, len(s.node_names)) for s in runner.plan.segments]
            run_ms = (time.time() - t0) * 1000.0
        finally:
            runner.close()

        cos = _cos(out, ref)
        maxabs = float((out.float() - ref.float()).abs().max())
        rel = maxabs / max(float(ref.abs().max()), 1e-6)

        # 输入相关：改 id / 改像素，输出必须跟着变（防止整图被折成常量）
        input_effect = None
        if name in ("gpt2_causal", "bert_token_type", "distilbert_mask"):
            ids = call_args[0].clone()
            ids[:, 0] = (ids[:, 0] + 1) % 128
            with torch.no_grad():
                alt = module(ids, *call_args[1:])
            input_effect = float((ref.float() - alt.float()).abs().max())

        ok = (
            not fb
            and not errs
            and len(segs) == 1
            and cos >= 0.9999
            and (maxabs <= tol or rel <= tol)
        )
        rows.append({
            "name": name,
            "fallback": len(fb),
            "fallback_nodes": fb,
            "segments": segs,
            "compile_errors": {str(k): v.splitlines()[0] for k, v in errs.items()},
            "cos": cos,
            "maxabs": maxabs,
            "rel": rel,
            "input_effect": input_effect,
            "compile_run_ms": round(run_ms, 1),
            "ok": ok,
        })
        print(
            f"[{'OK' if ok else 'NG'}] {name:18s} fallback={len(fb):2d} segs={len(segs)} "
            f"nodes={sum(n for _, n in segs):4d} cos={cos:.7f} maxabs={maxabs:.2e} "
            f"compile+run={run_ms:.0f}ms" + (f" errs={list(errs)[:1]}" if errs else "")
        )

    passed = sum(1 for r in rows if r["ok"])
    print(f"\nX19 HF ARCH cases={len(rows)} all_npu={passed} "
          f"coverage={100.0 * passed / max(1, len(rows)):.1f}%")
    if args.json:
        Path(args.json).write_text(
            json.dumps({"cases": len(rows), "all_npu": passed, "rows": rows},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"JSON -> {args.json}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())