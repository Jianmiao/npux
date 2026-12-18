"""X34：更多混合/MoE 架构整模型全 NPU（MiniMax + Jamba）。

在 X33 打穿 Qwen3-Next / Qwen3.5-MoE / Lfm2 混合层后，本轮继续扫两类
尚未纳入验收的架构（transformers 5.5.4）：

- **MiniMax**（`MiniMaxModel`）：`layer_types` 支持 `linear_attention` /
  `full_attention`，MoE 路由在默认 eager 实现下会导出
  `argsort`/`histc`/`grouped_mm_fallback`（不支持）；改用
  `experts_implementation="batched_mm"` 后整图 0 回退并编译通过。
- **Jamba**（`JambaModel`）：mamba + attention + MoE 混合架构。2 层 mamba、
  2 层 attention+MoE，以及 attention+mamba 混合均 0 回退编译通过。

本轮不新增 lowering / IR 算子（注册表保持 354 键），主要产出是架构覆盖与
基准回归证据。

覆盖（hidden=64、seq=8、f16、weights normal_(0,0.05)）：
minimax_linear / minimax_full / minimax_hybrid2 / jamba_mamba2 /
jamba_attn2 / jamba_mixed2。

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
        return self.m(input_ids=ids, use_cache=False).last_hidden_state


def build_cases():
    base = dict(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
        attention_dropout=0.0,
    )

    def _ids(seq=8):
        return (torch.randint(0, 128, (1, seq)),)

    def minimax(layers):
        from transformers import MiniMaxConfig, MiniMaxModel

        cfg = MiniMaxConfig(
            **base, num_hidden_layers=len(layers), layer_types=layers,
            num_local_experts=4, num_experts_per_tok=2,
            experts_implementation="batched_mm",
        )
        m = MiniMaxModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), _ids()

    def jamba(**extra):
        from transformers import JambaConfig, JambaModel

        cfg = JambaConfig(
            **base, num_hidden_layers=2, num_experts=4, num_experts_per_tok=2,
            experts_implementation="batched_mm", **extra,
        )
        m = JambaModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), _ids()

    return [
        ("minimax_linear", lambda: minimax(["linear_attention"])),
        ("minimax_full", lambda: minimax(["full_attention"])),
        ("minimax_hybrid2", lambda: minimax(["linear_attention", "full_attention"])),
        ("jamba_mamba2", lambda: jamba()),
        ("jamba_attn2", lambda: jamba(attn_layer_period=1, attn_layer_offset=0,
                                      expert_layer_period=1, expert_layer_offset=0)),
        ("jamba_mixed2", lambda: jamba(attn_layer_period=2, attn_layer_offset=0,
                                       expert_layer_period=2, expert_layer_offset=0)),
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
            print(f"[NG] {name:20s} export 失败: {type(exc).__name__}: {exc}", flush=True)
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
        finally:
            runner.close()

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
            f"[{'OK' if ok else 'NG'}] {name:20s} fallback={len(fb):3d} segs={len(segs)} "
            f"nodes={sum(n for _, n in segs):4d} graph_ops={graph_ops} "
            f"cos={cos:.7f} maxabs={maxabs:.2e} rel={rel:.3e} {run_ms:.0f}ms"
            + (f" errs={list(errs)[:1]}" if errs else ""),
            flush=True,
        )

    passed = sum(1 for r in rows if r.get("ok"))
    print(f"\nX34 HYBRID_ARCH cases={len(rows)} all_npu={passed} "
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