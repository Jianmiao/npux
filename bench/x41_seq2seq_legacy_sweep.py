"""X41：编码器-解码器（Seq2Seq）与遗留编码器整模型扫描。

两个族共 12 个架构（统一 hidden/d_model=64、4 头、f16、weights normal_(0,0.05)）：
- Seq2Seq（encoder+decoder 交叉注意力，encoder seq=8、decoder seq=6，1 层）：
  BART / Marian / mBART / M2M100 / Blenderbot / Pegasus；
- 遗留编码器（encoder-only，seq=8、2 层）：
  DeBERTa-v1 / CamemBERT / FlauBERT / XLM-RoBERTa / XLM-RoBERTa-XL / BertGeneration。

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

    def forward(self, ids):
        out = self.m(input_ids=ids)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


class _Seq2SeqWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids, dec):
        out = self.m(input_ids=ids, decoder_input_ids=dec)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


def build_cases():
    seq_kw = dict(
        vocab_size=64, d_model=64, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=128, decoder_ffn_dim=128, max_position_embeddings=64,
        dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
    )

    def seq2seq(module_name, cfg_name, model_name, extra=None):
        def make():
            import importlib

            mod = importlib.import_module(f"transformers.models.{module_name}")
            kw = dict(seq_kw)
            if extra:
                kw.update(extra)
            m = getattr(mod, model_name)(getattr(mod, cfg_name)(**kw))
            _init(m)
            args = (torch.randint(3, 32, (1, 8)), torch.randint(3, 32, (1, 6)))
            return _Seq2SeqWrap(m).eval(), args

        return make

    def enc(module_name, cfg_name, model_name, kw):
        def make():
            import importlib

            mod = importlib.import_module(f"transformers.models.{module_name}")
            m = getattr(mod, model_name)(getattr(mod, cfg_name)(**kw))
            _init(m)
            return _EncoderWrap(m).eval(), (torch.randint(0, 128, (1, 8)),)

        return make

    enc_kw = dict(
        vocab_size=128, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=128,
        max_position_embeddings=64,
    )
    flaubert_kw = dict(
        vocab_size=128, emb_dim=64, hidden_size=64, n_layers=2,
        n_heads=4, inner_dim=128, max_position_embeddings=64,
    )
    marian_extra = dict(
        pad_token_id=2, eos_token_id=2, bos_token_id=0,
        decoder_start_token_id=0, decoder_vocab_size=64,
    )
    return [
        ("bart", seq2seq("bart", "BartConfig", "BartModel")),
        ("marian", seq2seq("marian", "MarianConfig", "MarianModel", marian_extra)),
        ("mbart", seq2seq("mbart", "MBartConfig", "MBartModel")),
        ("m2m100", seq2seq("m2m_100", "M2M100Config", "M2M100Model")),
        ("blenderbot", seq2seq("blenderbot", "BlenderbotConfig", "BlenderbotModel")),
        ("pegasus", seq2seq("pegasus", "PegasusConfig", "PegasusModel")),
        ("deberta_v1", enc("deberta", "DebertaConfig", "DebertaModel", enc_kw)),
        ("camembert", enc("camembert", "CamembertConfig", "CamembertModel", enc_kw)),
        ("flaubert", enc("flaubert", "FlaubertConfig", "FlaubertModel", flaubert_kw)),
        ("xlm_roberta", enc("xlm_roberta", "XLMRobertaConfig", "XLMRobertaModel", enc_kw)),
        ("xlm_roberta_xl", enc("xlm_roberta_xl", "XLMRobertaXLConfig", "XLMRobertaXLModel", enc_kw)),
        ("bert_generation", enc("bert_generation", "BertGenerationConfig", "BertGenerationEncoder", enc_kw)),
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
    print(f"\nX41 seq2seq+legacy cases={len(rows)} all_npu={passed} "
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