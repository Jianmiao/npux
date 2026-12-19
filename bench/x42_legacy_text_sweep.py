"""X42：遗留文本架构第三轮整模型扫描（19 架构）。

统一 hidden/d_model=64、4 头、f16、weights normal_(0,0.05)：
- 本轮新增/修复后可跑（4）：
  ConvBERT（im2col lowering）/ CTRL（标量 f64 常量链降级）/
  SqueezeBERT（grouped 1×1 conv1d lowering）/ Nystromformer（max.default 全归约 lowering）；
- 原生直接通过（15）：
  BigBird / I-BERT / MobileBERT / RemBERT / Splinter /
  BioGPT / OpenAI-GPT / GPT-NeoX-Japanese /
  Megatron-BERT / MarkupLM / LUKE / LayoutLM /
  FSMT / PLBart / BlenderbotSmall。

断言口径同前：0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999、
maxabs ≤ 1e-2（或 rel ≤ 1e-2）。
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


class _EncoderWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids, bbox=None):
        if bbox is None:
            out = self.m(input_ids=ids)
        else:
            out = self.m(input_ids=ids, bbox=bbox)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


class _Seq2SeqWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids, dec):
        out = self.m(input_ids=ids, decoder_input_ids=dec)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


def build_cases():
    enc_kw = dict(
        vocab_size=128, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=128,
        max_position_embeddings=64,
    )
    dec_kw = dict(enc_kw, n_positions=64)

    def enc(module_name, cfg_name, model_name, kw, extra_args=()):
        def make():
            import importlib

            mod = importlib.import_module(f"transformers.models.{module_name}")
            m = getattr(mod, model_name)(getattr(mod, cfg_name)(**kw))
            _init(m)
            args = (torch.randint(3, 32, (1, 8)),) + tuple(
                a.clone() if torch.is_tensor(a) else a for a in extra_args
            )
            return _EncoderWrap(m).eval(), args

        return make

    def seq2seq(module_name, cfg_name, model_name, extra):
        def make():
            import importlib

            mod = importlib.import_module(f"transformers.models.{module_name}")
            m = getattr(mod, model_name)(getattr(mod, cfg_name)(**extra))
            _init(m)
            args = (torch.randint(3, 32, (1, 8)), torch.randint(3, 32, (1, 6)))
            return _Seq2SeqWrap(m).eval(), args

        return make

    seq_kw = dict(
        vocab_size=64, d_model=64, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=128, decoder_ffn_dim=128, max_position_embeddings=64,
        dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
    )
    bbox = torch.zeros(1, 8, 4, dtype=torch.long)

    return [
        ("big_bird", enc("big_bird", "BigBirdConfig", "BigBirdModel",
                         dict(enc_kw, attention_type="original_full"))),
        ("convbert", enc("convbert", "ConvBertConfig", "ConvBertModel", enc_kw)),
        ("ibert", enc("ibert", "IBertConfig", "IBertModel", enc_kw)),
        ("mobilebert", enc("mobilebert", "MobileBertConfig", "MobileBertModel",
                           dict(enc_kw, intra_bottleneck_size=64, embedding_size=64,
                                true_hidden_size=64, intermediate_size=128))),
        ("rembert", enc("rembert", "RemBertConfig", "RemBertModel", enc_kw)),
        ("squeezebert", enc("squeezebert", "SqueezeBertConfig", "SqueezeBertModel",
                            dict(enc_kw, embedding_size=64))),
        ("splinter", enc("splinter", "SplinterConfig", "SplinterModel", enc_kw)),
        ("nystromformer", enc("nystromformer", "NystromformerConfig", "NystromformerModel",
                              dict(enc_kw, num_landmarks=4, segment_means_seq_len=8))),
        ("biogpt", enc("biogpt", "BioGptConfig", "BioGptModel", dec_kw)),
        ("ctrl", enc("ctrl", "CTRLConfig", "CTRLModel", dec_kw)),
        ("openai_gpt", enc("openai", "OpenAIGPTConfig", "OpenAIGPTModel", dec_kw)),
        ("gpt_neox_japanese", enc("gpt_neox_japanese", "GPTNeoXJapaneseConfig",
                                  "GPTNeoXJapaneseModel", dec_kw)),
        ("megatron_bert", enc("megatron_bert", "MegatronBertConfig",
                              "MegatronBertModel", enc_kw)),
        ("markuplm", enc("markuplm", "MarkupLMConfig", "MarkupLMModel",
                         dict(enc_kw, max_2d_position_embeddings=64))),
        ("luke", enc("luke", "LukeConfig", "LukeModel",
                     dict(enc_kw, entity_vocab_size=64, entity_emb_size=64))),
        ("layoutlm", enc("layoutlm", "LayoutLMConfig", "LayoutLMModel",
                         dict(enc_kw, max_2d_position_embeddings=64),
                         extra_args=(bbox,))),
        ("fsmt", seq2seq("fsmt", "FSMTConfig", "FSMTModel", dict(
            vocab_size=64, src_vocab_size=64, tgt_vocab_size=64, langs=["en", "fr"],
            d_model=64, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=4, decoder_attention_heads=4,
            encoder_ffn_dim=128, decoder_ffn_dim=128, max_position_embeddings=64,
            dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
            decoder_start_token_id=2, bos_token_id=2, pad_token_id=1, eos_token_id=0,
        ))),
        ("plbart", seq2seq("plbart", "PLBartConfig", "PLBartModel", seq_kw)),
        ("blenderbot_small", seq2seq("blenderbot_small", "BlenderbotSmallConfig",
                                     "BlenderbotSmallModel", dict(
            seq_kw, pad_token_id=0, bos_token_id=1, eos_token_id=2,
            decoder_start_token_id=1,
        ))),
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
    print(f"\nX42 legacy text sweep cases={len(rows)} all_npu={passed} "
          f"coverage={100.0 * passed / max(1, len(rows)):.1f}%", flush=True)
    if args.json:
        Path(args.json).write_text(
            json.dumps({"total": len(rows), "passed": passed, "rows": rows},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())