"""X40：编码器 / 遗留架构覆盖（Reformer / RoFormer / DeBERTa-v2 / MPNet / RoBERTa-PreLayerNorm / ELECTRA）。

探查（transformers 5.5.4，hidden=64、seq=8、2 层、4 头）：
- Reformer：`_inline_grad_enabled_hops` 内联 `wrap_with_set_grad_enabled` HOP
  后，torch 2.14 的 `graph_signature.output_specs[].arg` 是 `TensorArgument`
  包装对象而非 `fx.Node`，旧代码不同步输出规格名会导致 DCE 尝试擦除仍被
  graph output 使用的节点（`dropout_11`）而导出失败；本轮按名字同步后
  `attn_layers=['local', 'local']` 整网 0 回退单段全 NPU（LSH 路径仍有
  `randn` / `argsort` / `empty` int64 / `scatter_` 回退，见边界记录）。
- RoFormer：导出图使用 `aten.reshape_as.default`，补齐 reshape 别名后 0 回退。
- DeBERTa-v2 / MPNet / RoBERTa-PreLayerNorm / ELECTRA：小配置直接导出且
  单段全 NPU，本轮纳入固定基准。

断言口径同 X39：0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999、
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


class _LastHidden(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids):
        out = self.m(input_ids=ids)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


def build_cases():
    def wrap(model_cls, cfg_cls, cfg_kwargs):
        m = model_cls(cfg_cls(**cfg_kwargs))
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def reformer():
        from transformers import ReformerConfig, ReformerModel

        return wrap(ReformerModel, ReformerConfig, dict(
            vocab_size=128, hidden_size=64, attention_head_size=16,
            attn_layers=["local", "local"], feed_forward_size=128,
            max_position_embeddings=64, num_attention_heads=4,
            num_hashes=2, local_attn_chunk_length=4, lsh_attn_chunk_length=4,
            num_buckets=4, hidden_dropout_prob=0.0,
            local_attention_probs_dropout_prob=0.0,
            lsh_attention_probs_dropout_prob=0.0, axial_pos_embds=False,
        ))

    def roformer():
        from transformers import RoFormerConfig, RoFormerModel

        return wrap(RoFormerModel, RoFormerConfig, dict(
            vocab_size=128, embedding_size=64, hidden_size=64,
            num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
            max_position_embeddings=64, rotary_value=False,
            attention_probs_dropout_prob=0.0, hidden_dropout_prob=0.0,
        ))

    def deberta_v2():
        from transformers import DebertaV2Config, DebertaV2Model

        return wrap(DebertaV2Model, DebertaV2Config, dict(
            vocab_size=128, hidden_size=64, num_hidden_layers=2,
            num_attention_heads=4, intermediate_size=128,
            max_position_embeddings=64, position_biased_input=False,
            relative_attention=True, type_vocab_size=0,
        ))

    def mpnet():
        from transformers import MPNetConfig, MPNetModel

        return wrap(MPNetModel, MPNetConfig, dict(
            vocab_size=128, hidden_size=64, num_hidden_layers=2,
            num_attention_heads=4, intermediate_size=128,
            max_position_embeddings=64,
        ))

    def roberta_prelayernorm():
        from transformers import RobertaPreLayerNormConfig, RobertaPreLayerNormModel

        return wrap(RobertaPreLayerNormModel, RobertaPreLayerNormConfig, dict(
            vocab_size=128, hidden_size=64, num_hidden_layers=2,
            num_attention_heads=4, intermediate_size=128,
            max_position_embeddings=66, type_vocab_size=1,
        ))

    def electra():
        from transformers import ElectraConfig, ElectraModel

        return wrap(ElectraModel, ElectraConfig, dict(
            vocab_size=128, embedding_size=64, hidden_size=64,
            num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
            max_position_embeddings=64,
        ))

    return [
        ("reformer", reformer),
        ("roformer", roformer),
        ("deberta_v2", deberta_v2),
        ("mpnet", mpnet),
        ("roberta_prelayernorm", roberta_prelayernorm),
        ("electra", electra),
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
    print(f"\nX40 encoder cases={len(rows)} all_npu={passed} "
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