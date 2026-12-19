"""X39：杂项剩余架构覆盖（FNet / Chameleon / Gemma3n-Text）。

探查（transformers 5.5.4，hidden=64、seq=8）：
- FNet：默认 Fourier 路径导出为 `aten.fft_fftn.default → aten.real.default`，
  NPUX 无复数/FFT IR；X39 在导出后把实数 2D DFT 实部改写成两路实数矩阵乘
  （cos·cos − sin·sin，矩阵由 arange→mul→cos/sin 生成并交给 X25 trig_fold
  静态折成权重）；
- Chameleon：补 `vocabulary_map={"<image>": ...}` 后文本模型可直接导出，0 回退；
- Gemma3n-Text：需显式 `layer_types` + `num_kv_shared_layers=0` 避免小配置下
  KV 共享层索引为空；导出里的 `aten.multiply.Tensor` 补成 Mul 别名。

断言口径同 X38：0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999、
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

    def fnet():
        from transformers import FNetConfig, FNetModel

        return wrap(FNetModel, FNetConfig, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, max_position_embeddings=64,
            type_vocab_size=2, hidden_dropout_prob=0.0,
            use_tpu_fourier_optimizations=False,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ))

    def chameleon():
        from transformers import ChameleonConfig, ChameleonModel

        return wrap(ChameleonModel, ChameleonConfig, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64, use_cache=False,
            attention_dropout=0.0,
            vocabulary_map={"<image>": 120},
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ))

    def gemma3n_text():
        from transformers import Gemma3nTextConfig, Gemma3nTextModel

        return wrap(Gemma3nTextModel, Gemma3nTextConfig, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=64, use_cache=False,
            layer_types=["sliding_attention", "full_attention"],
            num_kv_shared_layers=0,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ))

    return [
        ("fnet", fnet),
        ("chameleon", chameleon),
        ("gemma3n_text", gemma3n_text),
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
    print(f"\nX39 misc cases={len(rows)} all_npu={passed} "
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