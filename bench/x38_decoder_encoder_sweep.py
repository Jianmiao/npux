"""X38：剩余 Decoder / Encoder 架构覆盖（CodeGen、XLNet、ModernBERT、BitNet、Helium 等）。

探查结论（transformers 5.5.4，hidden=64、seq=8）：
- 16 个可构造且可导出的剩余 Decoder / Encoder 架构全部跑通：
  CodeGen / XLNet / ModernBERT / ModernBERTDecoder / BitNet / Helium /
  NanoChat / EuroBERT / GLM / DiffLlama / NomicBERT / ERNIE / MegatronBERT /
  ALBERT / GPT-Neo / XLM；
- 其中 GPT-Neo、XLM 暴露并修复了 4 个前端问题：4D einsum 输出重排、
  bool lifted weight 的 slice 常量内联、掩码 sum→unsqueeze 浮点链 dtype 传播、
  where 的 f16 大负常量溢出与 (a-c)*m 抵消；
- 统一小配置：vocab=128、hidden=64、2 层、4 头；部分架构需要显式
  pad/bos/eos/cls/sep token id < vocab（否则 embedding padding_idx 越界）。

断言口径：0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999、maxabs ≤ 1e-2
（或相对 ref 峰值 ≤ 1e-2）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import Counter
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


def _init(module, scale: float = 0.05) -> None:
    with torch.no_grad():
        for p in module.parameters():
            if p.dtype.is_floating_point:
                p.normal_(0.0, scale)


class _LastHidden(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids):
        out = self.m(input_ids=ids)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


def build_cases():
    common = dict(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, attention_dropout=0.0,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )

    def wrap(model_cls, cfg_cls, cfg_kwargs):
        m = model_cls(cfg_cls(**cfg_kwargs))
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def codegen():
        from transformers import CodeGenConfig, CodeGenModel

        return wrap(CodeGenModel, CodeGenConfig, dict(
            vocab_size=128, n_positions=64, n_ctx=64, n_embd=64, n_layer=2,
            n_head=4, rotary_dim=16, attn_pdrop=0.0, embd_pdrop=0.0,
            resid_pdrop=0.0, tie_word_embeddings=False,
        ))

    def xlnet():
        from transformers import XLNetConfig, XLNetModel

        return wrap(XLNetModel, XLNetConfig, dict(
            vocab_size=128, d_model=64, n_layer=2, n_head=4, d_inner=128,
            mem_len=0, use_mems_eval=False, dropout=0.0, attn_type="bi",
        ))

    def modernbert(cls_name, model_name):
        import transformers as t

        return wrap(getattr(t, model_name), getattr(t, cls_name), dict(
            **common, cls_token_id=0, sep_token_id=1,
        ))

    def bitnet():
        from transformers import BitNetConfig, BitNetModel

        return wrap(BitNetModel, BitNetConfig, dict(**common))

    def helium():
        from transformers import HeliumConfig, HeliumModel

        return wrap(HeliumModel, HeliumConfig, dict(**common, head_dim=16))

    def nanochat():
        from transformers import NanoChatConfig, NanoChatModel

        return wrap(NanoChatModel, NanoChatConfig, dict(
            **common, hidden_act="relu2",
        ))

    def eurobert():
        from transformers import EuroBertConfig, EuroBertModel

        return wrap(EuroBertModel, EuroBertConfig, dict(**common))

    def glm():
        from transformers import GlmConfig, GlmModel

        return wrap(GlmModel, GlmConfig, dict(**common, head_dim=16))

    def diffllama():
        from transformers import DiffLlamaConfig, DiffLlamaModel

        return wrap(DiffLlamaModel, DiffLlamaConfig, dict(**common))

    def nomic_bert():
        from transformers import NomicBertConfig, NomicBertModel

        return wrap(NomicBertModel, NomicBertConfig, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4,
            max_position_embeddings=64,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ))

    def ernie_like(cls_name, model_name):
        import transformers as t

        return wrap(getattr(t, model_name), getattr(t, cls_name), dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4,
            max_position_embeddings=64, hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ))

    def albert():
        from transformers import AlbertConfig, AlbertModel

        return wrap(AlbertModel, AlbertConfig, dict(
            vocab_size=128, embedding_size=64, hidden_size=64,
            intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, max_position_embeddings=64,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ))

    def gpt_neo():
        from transformers import GPTNeoConfig, GPTNeoModel

        return wrap(GPTNeoModel, GPTNeoConfig, dict(
            vocab_size=128, max_position_embeddings=64, hidden_size=64,
            num_layers=2, attention_types=[[["global", "local"], 1]],
            num_heads=4, intermediate_size=128, attention_dropout=0.0,
        ))

    def xlm():
        from transformers import XLMConfig, XLMModel

        return wrap(XLMModel, XLMConfig, dict(
            vocab_size=128, emb_dim=64, n_layers=2, n_heads=4,
            max_position_embeddings=64, dropout=0.0, attention_dropout=0.0,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ))

    return [
        ("codegen", codegen),
        ("xlnet", xlnet),
        ("modernbert", lambda: modernbert("ModernBertConfig", "ModernBertModel")),
        ("modernbert_decoder", lambda: modernbert("ModernBertDecoderConfig", "ModernBertDecoderModel")),
        ("bitnet", bitnet),
        ("helium", helium),
        ("nanochat", nanochat),
        ("eurobert", eurobert),
        ("glm", glm),
        ("diffllama", diffllama),
        ("nomic_bert", nomic_bert),
        ("ernie", lambda: ernie_like("ErnieConfig", "ErnieModel")),
        ("megatron_bert", lambda: ernie_like("MegatronBertConfig", "MegatronBertModel")),
        ("albert", albert),
        ("gpt_neo", gpt_neo),
        ("xlm", xlm),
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
        print(f"... {name}", flush=True)
        t0 = time.time()
        torch.manual_seed(0)
        try:
            module, call_args = ctor()
            with torch.no_grad():
                ref = module(*call_args)
            runner = TorchExportRunner.from_module(
                module, call_args, backend=backend, dtype="float16", fallback_device="cpu"
            )
        except Exception as exc:
            rows.append({
                "name": name, "stage": "export", "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc().splitlines()[-6:],
            })
            print(f"[NG] {name:24s} export 失败: {type(exc).__name__}: {exc}", flush=True)
            continue
        try:
            runner.compile()
            out = runner.run(*call_args)
            errs = dict(runner.compile_errors)
            fb = list(runner.plan.fallback_nodes)
            segs = [(s.kind, len(s.node_names)) for s in runner.plan.segments]
            graph = runner.plan.segments[0].graph if runner.plan.segments else None
            graph_ops = len(graph.ops) if graph is not None else 0
            ir_types = dict(Counter(o.type for o in graph.ops)) if graph is not None else {}
            run_ms = (time.time() - t0) * 1000.0
        except Exception as exc:
            rows.append({
                "name": name, "stage": "run", "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc().splitlines()[-6:],
            })
            print(f"[NG] {name:24s} 运行失败: {type(exc).__name__}: {exc}", flush=True)
            continue
        finally:
            try:
                runner.close()
            except Exception:
                pass

        cos = _cos(out, ref)
        maxabs = float((out.float() - ref.float()).abs().max())
        rel = maxabs / max(float(ref.abs().max()), 1e-6)
        ok = not fb and not errs and len(segs) == 1 and cos >= 0.9999 and (maxabs <= 1e-2 or rel <= 1e-2)
        rows.append({
            "name": name, "stage": "run", "ok": ok,
            "fallback": len(fb), "fallback_nodes": fb,
            "segments": segs, "graph_ops": graph_ops, "ir_types": ir_types,
            "compile_errors": {str(k): v.splitlines()[0] for k, v in errs.items()},
            "cos": cos, "maxabs": maxabs, "rel": rel,
            "compile_run_ms": round(run_ms, 1),
        })
        print(
            f"[{'OK' if ok else 'NG'}] {name:24s} fallback={len(fb):3d} segs={len(segs)} "
            f"nodes={sum(n for _, n in segs):4d} graph_ops={graph_ops} "
            f"cos={cos:.7f} maxabs={maxabs:.2e} rel={rel:.3e} {run_ms:.0f}ms"
            + (f" errs={list(errs)[:1]}" if errs else ""),
            flush=True,
        )

    passed = sum(1 for r in rows if r.get("ok"))
    print(f"\nX38 decoder/encoder cases={len(rows)} all_npu={passed} "
          f"coverage={100.0 * passed / max(1, len(rows)):.1f}%", flush=True)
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