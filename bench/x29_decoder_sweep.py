"""X29：MoE 稀疏路由层全 NPU——transformers `batched_mm` 路径。

X24–X28 的 MoE 架构都只覆盖 dense 层（first_k_dense_replace≥1 等）；真正走稀疏
路由的层会经过 topk 的 indices 输出、int 运行时索引、比较 bool 掩码和原地
masked_fill_。X29 补齐这几段 lowering：

- `topk(...).indices`：TopK 双输出（values+indices），indices 走 int32 激活通道；
- 吸收 topk 节点时允许 values(0)/indices(1) 两个 getitem 都参与；
- bool 掩码白名单补 `masked_fill_.Scalar/Tensor`（batched_mm 的 invalid_mask 链）；
- `_emit_clip` 单边界默认值修正（`clamp(x, max=7)` 之前把默认 min 写反成 +fmax）。

验证 8 个代表性 MoE 架构的稀疏层：qwen2_moe/qwen3_moe/mixtral/olmoe/flex_olmo/
afmoe/gptoss/lfm2_moe，全部经 `experts_implementation='batched_mm'`。

断言口径：0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999、maxabs ≤ 1e-2
（或相对 ref 峰值 ≤ 1e-2）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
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
        vocab_size=128, hidden_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )

    def qwen2_moe_sparse():
        from transformers import Qwen2MoeConfig, Qwen2MoeModel

        cfg = Qwen2MoeConfig(
            **base, intermediate_size=128, moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1,
            experts_implementation="batched_mm",
        )
        m = Qwen2MoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def qwen3_moe_sparse():
        from transformers import Qwen3MoeConfig, Qwen3MoeModel

        cfg = Qwen3MoeConfig(
            **base, intermediate_size=128, moe_intermediate_size=64,
            num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1,
            experts_implementation="batched_mm",
        )
        m = Qwen3MoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def mixtral_sparse():
        from transformers import MixtralConfig, MixtralModel

        cfg = MixtralConfig(
            **base, intermediate_size=128, num_local_experts=4,
            num_experts_per_tok=2, experts_implementation="batched_mm",
        )
        m = MixtralModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def olmoe_sparse():
        from transformers import OlmoeConfig, OlmoeModel

        cfg = OlmoeConfig(
            **base, intermediate_size=64, num_experts=4,
            num_experts_per_tok=2, experts_implementation="batched_mm",
        )
        m = OlmoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def flex_olmo_sparse():
        from transformers import FlexOlmoConfig, FlexOlmoModel

        cfg = FlexOlmoConfig(
            **base, intermediate_size=64, num_experts=4,
            num_experts_per_tok=2, experts_implementation="batched_mm",
        )
        m = FlexOlmoModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def afmoe_sparse():
        from transformers import AfmoeConfig, AfmoeModel

        cfg = AfmoeConfig(
            **base, head_dim=16, intermediate_size=128, moe_intermediate_size=64,
            num_dense_layers=0, num_experts=4, num_experts_per_tok=2,
            num_shared_experts=1, layer_types=["full_attention"],
            experts_implementation="batched_mm",
        )
        m = AfmoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def gptoss_sparse():
        from transformers import GptOssConfig, GptOssModel

        cfg = GptOssConfig(
            **base, intermediate_size=128, num_local_experts=4,
            num_experts_per_tok=2, head_dim=16, layer_types=["full_attention"],
            experts_implementation="batched_mm",
        )
        m = GptOssModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def lfm2_moe_sparse():
        from transformers import Lfm2MoeConfig, Lfm2MoeModel

        cfg = Lfm2MoeConfig(
            **base, intermediate_size=128, moe_intermediate_size=64,
            num_experts=4, num_experts_per_tok=2, num_dense_layers=0,
            layer_types=["full_attention"], experts_implementation="batched_mm",
        )
        m = Lfm2MoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    return [
        ("qwen2_moe_sparse", qwen2_moe_sparse),
        ("qwen3_moe_sparse", qwen3_moe_sparse),
        ("mixtral_sparse", mixtral_sparse),
        ("olmoe_sparse", olmoe_sparse),
        ("flex_olmo_sparse", flex_olmo_sparse),
        ("afmoe_sparse", afmoe_sparse),
        ("gptoss_sparse", gptoss_sparse),
        ("lfm2_moe_sparse", lfm2_moe_sparse),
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
            print(f"[NG] {name:18s} export 失败: {type(exc).__name__}: {exc}", flush=True)
            continue
        try:
            runner.compile()
            out = runner.run(*call_args)
            errs = dict(runner.compile_errors)
            fb = list(runner.plan.fallback_nodes)
            segs = [(s.kind, len(s.node_names)) for s in runner.plan.segments]
            graph_ops = len(runner.plan.segments[0].graph.ops) if runner.plan.segments else 0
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
            "segments": segs, "graph_ops": graph_ops,
            "compile_errors": {str(k): v.splitlines()[0] for k, v in errs.items()},
            "cos": cos, "maxabs": maxabs, "rel": rel,
            "compile_run_ms": round(run_ms, 1),
        })
        print(
            f"[{'OK' if ok else 'NG'}] {name:18s} fallback={len(fb):3d} segs={len(segs)} "
            f"nodes={sum(n for _, n in segs):4d} graph_ops={graph_ops} "
            f"cos={cos:.7f} maxabs={maxabs:.2e} rel={rel:.3e} {run_ms:.0f}ms"
            + (f" errs={list(errs)[:1]}" if errs else ""),
            flush=True,
        )

    passed = sum(1 for r in rows if r["ok"])
    print(f"\nX29 DECODER SWEEP cases={len(rows)} all_npu={passed} "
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