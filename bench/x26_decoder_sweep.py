"""X26：decoder 类架构第五轮——MoE/MLA 架构的 dense 层 + 2025/2026 新 dense decoder。

X24/X25 记录了 `qwen2_moe` MoE 路由链与 `deepseek_v3` 未用正确微型 config 的缺口。
本轮验证两件事：
- 两个大型 MoE/MLA 架构的 **dense 层路径** 已经可以 0 回退单段全 NPU：
  - `deepseek_v3_dense`：`first_k_dense_replace=1`，第 0 层 dense MLP + MLA attention
    （q_lora_rank / kv_lora_rank / qk_nope_head_dim / qk_rope_head_dim / v_head_dim）；
  - `qwen2_moe_dense`：`decoder_sparse_step=2` 使第 0 层走 dense MLP（共享专家路径之外）。
- 顺带扫 2025/2026 新 dense decoder 家族：`ministral` / `ministral3` / `gemma4_text` /
  `lfm2_attn`（Lfm2 的 full-attention 层）/ `xglm`。

断言口径同 X24/X25：0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999 且
maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）。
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
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4,
        max_position_embeddings=64,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )

    def deepseek_v3_dense():
        from transformers import DeepseekV3Config, DeepseekV3Model

        cfg = DeepseekV3Config(
            **base, num_key_value_heads=4,
            moe_intermediate_size=64, n_shared_experts=1, n_routed_experts=4,
            routed_scaling_factor=1.0, kv_lora_rank=16, q_lora_rank=16,
            qk_rope_head_dim=8, v_head_dim=16, qk_nope_head_dim=16,
            n_group=2, topk_group=1, num_experts_per_tok=2,
            first_k_dense_replace=1, attention_bias=False,
        )
        m = DeepseekV3Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def qwen2_moe_dense():
        from transformers import Qwen2MoeConfig, Qwen2MoeModel

        cfg = Qwen2MoeConfig(
            **base, num_key_value_heads=2,
            moe_intermediate_size=64, shared_expert_intermediate_size=64,
            num_experts=4, num_experts_per_tok=2,
            decoder_sparse_step=2,  # 第 0 层走 dense MLP（transformers 语义）
        )
        m = Qwen2MoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def ministral():
        from transformers import MinistralConfig, MinistralModel

        cfg = MinistralConfig(**base, num_key_value_heads=2, head_dim=16)
        m = MinistralModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def ministral3():
        from transformers import Ministral3Config, Ministral3Model

        cfg = Ministral3Config(**base, num_key_value_heads=2, head_dim=16)
        m = Ministral3Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def gemma4_text():
        from transformers import Gemma4TextConfig, Gemma4TextModel

        cfg = Gemma4TextConfig(
            **base, num_key_value_heads=2, head_dim=16,
            layer_types=["full_attention"], global_head_dim=16,
            num_global_key_value_heads=2, num_kv_shared_layers=0,
        )
        m = Gemma4TextModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def lfm2_attn():
        from transformers import Lfm2Config, Lfm2Model

        cfg = Lfm2Config(
            **base, num_key_value_heads=2,
            layer_types=["full_attention"], full_attn_idxs=[0],
        )
        m = Lfm2Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def xglm():
        from transformers import XGLMConfig, XGLMModel

        cfg = XGLMConfig(
            vocab_size=128, d_model=64, ffn_dim=128, num_layers=1,
            attention_heads=4, max_position_embeddings=64,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        )
        m = XGLMModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    return [
        ("deepseek_v3_dense", deepseek_v3_dense),
        ("qwen2_moe_dense", qwen2_moe_dense),
        ("ministral", ministral),
        ("ministral3", ministral3),
        ("gemma4_text", gemma4_text),
        ("lfm2_attn", lfm2_attn),
        ("xglm", xglm),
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
    print(f"\nX26 DECODER SWEEP cases={len(rows)} all_npu={passed} "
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