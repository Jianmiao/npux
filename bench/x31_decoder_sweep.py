"""X31：第三轮稀疏 MoE / MLA-DSA 架构覆盖（8 个新架构单段全 NPU）。

X30 已把分组路由 / sparsemixer / MLA-MoE 的 7 个架构收口；本轮继续扫
transformers 5.5 的稀疏 MoE 家族，并补两类此前回退的算子形态：

- **多索引 scatter**：`_lower_scatter_value` 从「index 在 scatter 维长度 1」
  扩展到任意静态 K（逐切片 one-hot 后取并集，重复索引同一标量值语义不变）；
  同时 `_lower_const_fill` 把 `full(-inf)` 等非有限常量夹到 ±30000，避免
  `inf * 0 = NaN`（GLM-MoE-DSA 的 `index_mask = full(-inf).scatter_(-1, topk, 0)`）。
- **DSA 稀疏注意力 bool 掩码链**：`_MASK_USERS` 补 `select.int` / `alias.default`
  / `add.Tensor`，让 `and → expand → select/alias → add → sdpa` 的布尔掩码链
  标成 0/1 数值掩码后全 NPU 下沉。

本轮覆盖（均 1 层、hidden=64、seq=8、f16、weights normal_(0,0.05)、
`experts_implementation="batched_mm"`）：
deepseek_v3 / dots1 / glm4_moe_lite / hunyuan_v1_moe / minimax_m2 /
qwen3_next(full_attention 层) / qwen3_5_moe(full_attention 层) / glm_moe_dsa。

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
    # base 里不放 num_key_value_heads：部分 config 构造器把它作显式参数，重复传会 TypeError
    base = dict(
        vocab_size=128, hidden_size=64,
        num_hidden_layers=1, num_attention_heads=4,
        max_position_embeddings=64,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )

    def deepseek_v3_sparse():
        from transformers import DeepseekV3Config, DeepseekV3Model

        cfg = DeepseekV3Config(
            **base, num_key_value_heads=4, intermediate_size=128,
            moe_intermediate_size=64, n_shared_experts=1, n_routed_experts=4,
            kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8,
            v_head_dim=16, qk_nope_head_dim=16, n_group=2, topk_group=1,
            num_experts_per_tok=2, first_k_dense_replace=0,
            routed_scaling_factor=1.0, norm_topk_prob=True,
            experts_implementation="batched_mm",
        )
        m = DeepseekV3Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def dots1_sparse():
        from transformers import Dots1Config, Dots1Model

        cfg = Dots1Config(
            **base, num_key_value_heads=2, intermediate_size=128,
            moe_intermediate_size=64, n_shared_experts=1, n_routed_experts=4,
            n_group=2, topk_group=1, num_experts_per_tok=2,
            first_k_dense_replace=0, layer_types=["full_attention"],
            experts_implementation="batched_mm",
        )
        m = Dots1Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def glm4_moe_lite_sparse():
        from transformers import Glm4MoeLiteConfig, Glm4MoeLiteModel

        cfg = Glm4MoeLiteConfig(
            **base, num_key_value_heads=4, intermediate_size=128,
            moe_intermediate_size=64, n_shared_experts=1, n_routed_experts=4,
            kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8,
            v_head_dim=16, qk_nope_head_dim=16, n_group=2, topk_group=1,
            num_experts_per_tok=2, mlp_layer_types=["moe"],
            experts_implementation="batched_mm",
        )
        m = Glm4MoeLiteModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def hunyuan_v1_moe_sparse():
        from transformers import HunYuanMoEV1Config, HunYuanMoEV1Model

        cfg = HunYuanMoEV1Config(
            **base, num_key_value_heads=2, intermediate_size=128,
            num_experts=4, moe_topk=2, head_dim=16,
            experts_implementation="batched_mm",
        )
        m = HunYuanMoEV1Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def minimax_m2_sparse():
        from transformers import MiniMaxM2Config, MiniMaxM2Model

        cfg = MiniMaxM2Config(
            **base, num_key_value_heads=2, intermediate_size=128,
            num_local_experts=4, num_experts_per_tok=2, head_dim=16,
            experts_implementation="batched_mm",
        )
        m = MiniMaxM2Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def _qwen_linear_attention(moe_cls, text_cls, with_sparse_step: bool):
        kw = dict(
            **base, num_key_value_heads=2, head_dim=16,
            linear_conv_kernel_dim=4, linear_key_head_dim=16,
            linear_value_head_dim=16, linear_num_key_heads=2,
            linear_num_value_heads=2, intermediate_size=128,
            moe_intermediate_size=64, shared_expert_intermediate_size=64,
            num_experts_per_tok=2, num_experts=4,
            layer_types=["full_attention"], experts_implementation="batched_mm",
        )
        if with_sparse_step:
            kw["decoder_sparse_step"] = 1
        cfg = moe_cls(**kw)
        m = text_cls(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def qwen3_next_sparse():
        from transformers import Qwen3NextConfig, Qwen3NextModel

        return _qwen_linear_attention(Qwen3NextConfig, Qwen3NextModel, True)

    def qwen3_5_moe_sparse():
        from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel

        return _qwen_linear_attention(Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel, False)

    def glm_moe_dsa_sparse():
        from transformers import GlmMoeDsaConfig, GlmMoeDsaModel

        cfg = GlmMoeDsaConfig(
            **base, num_key_value_heads=4, intermediate_size=128,
            moe_intermediate_size=64, n_shared_experts=1, n_routed_experts=4,
            kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8,
            v_head_dim=16, qk_nope_head_dim=16, n_group=2, topk_group=1,
            num_experts_per_tok=2, mlp_layer_types=["moe"],
            index_topk=8, index_head_dim=16, index_n_heads=2,
            experts_implementation="batched_mm",
        )
        m = GlmMoeDsaModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    return [
        ("deepseek_v3_sparse", deepseek_v3_sparse),
        ("dots1_sparse", dots1_sparse),
        ("glm4_moe_lite_sparse", glm4_moe_lite_sparse),
        ("hunyuan_v1_moe_sparse", hunyuan_v1_moe_sparse),
        ("minimax_m2_sparse", minimax_m2_sparse),
        ("qwen3_next_sparse", qwen3_next_sparse),
        ("qwen3_5_moe_sparse", qwen3_5_moe_sparse),
        ("glm_moe_dsa_sparse", glm_moe_dsa_sparse),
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
            print(f"[NG] {name:22s} export 失败: {type(exc).__name__}: {exc}", flush=True)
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
            f"[{'OK' if ok else 'NG'}] {name:22s} fallback={len(fb):3d} segs={len(segs)} "
            f"nodes={sum(n for _, n in segs):4d} graph_ops={graph_ops} "
            f"cos={cos:.7f} maxabs={maxabs:.2e} rel={rel:.3e} {run_ms:.0f}ms"
            + (f" errs={list(errs)[:1]}" if errs else ""),
            flush=True,
        )

    passed = sum(1 for r in rows if r["ok"])
    print(f"\nX31 DECODER SWEEP cases={len(rows)} all_npu={passed} "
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