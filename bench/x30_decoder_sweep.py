"""X30：剩余 MoE 稀疏路由架构（分组路由 / sparsemixer / MLA-MoE）全 NPU。

X29 打通了 qwen2_moe/qwen3_moe/mixtral/olmoe/flex_olmo/afmoe/gptoss/lfm2_moe 的
`batched_mm` 稀疏层；本轮补齐这些架构都绕不开、但之前仍回退的几类算子形态：

- router 权重被显式 `to(torch.float32)` 包一层 cast：`_lifted_weight_name` 沿
  cast/clone/detach/alias 透传节点剥到真实的 lifted 权重名；
- MoE 分组路由的 `zeros_like(scores).scatter_(1, topk_group_idx[:, None], 1.0)`
  掩码：`_lower_scatter_value` 用数值 one-hot 比较公式下沉（支持 ±inf 标量，
  按 `_safe_f16_scalar` 钳成有限大值，避免 `inf * 0 = NaN`）；
- `max.dim` / `min.dim` 的 values + indices 双输出：indices 走 ArgMax/ArgMin，
  `_emit_argmax` 的 keepdims=1 路径改为别名输出（不再发 vpux 不支持的 Identity）；
- `torch.concat` 的 `aten.concat.default` 别名补齐到 cat lowering。

验证 7 个此前仍回退（或仅验证过 dense 层）的架构稀疏层：
glm4_moe / exaone_moe / solar_open / deepseek_v2 / mistral4 / ernie45_moe / phimoe。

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

    def glm4_moe_sparse():
        from transformers import Glm4MoeConfig, Glm4MoeModel

        cfg = Glm4MoeConfig(
            **base, num_key_value_heads=2, intermediate_size=128,
            moe_intermediate_size=64, n_shared_experts=1, n_routed_experts=4,
            n_group=2, topk_group=1, num_experts_per_tok=2,
            first_k_dense_replace=0, experts_implementation="batched_mm",
        )
        m = Glm4MoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def exaone_moe_sparse():
        from transformers import ExaoneMoeConfig, ExaoneMoeModel

        cfg = ExaoneMoeConfig(
            **base, num_key_value_heads=2, intermediate_size=128,
            moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2,
            num_shared_experts=1, first_k_dense_replace=0,
            experts_implementation="batched_mm",
        )
        m = ExaoneMoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def solar_open_sparse():
        from transformers import SolarOpenConfig, SolarOpenModel

        cfg = SolarOpenConfig(
            **base, num_key_value_heads=2, intermediate_size=128, head_dim=16,
            moe_intermediate_size=64, n_shared_experts=1, n_routed_experts=4,
            n_group=2, topk_group=1, num_experts_per_tok=2,
            experts_implementation="batched_mm",
        )
        m = SolarOpenModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def _deepseek_style(moe_cls, text_cls):
        cfg = moe_cls(
            **base, num_key_value_heads=4, intermediate_size=128,
            moe_intermediate_size=64, n_shared_experts=1, n_routed_experts=4,
            kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8,
            v_head_dim=16, qk_nope_head_dim=16, n_group=2, topk_group=1,
            num_experts_per_tok=2, first_k_dense_replace=0,
            experts_implementation="batched_mm",
        )
        m = text_cls(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def deepseek_v2_sparse():
        from transformers import DeepseekV2Config, DeepseekV2Model

        return _deepseek_style(DeepseekV2Config, DeepseekV2Model)

    def mistral4_sparse():
        from transformers import Mistral4Config, Mistral4Model

        return _deepseek_style(Mistral4Config, Mistral4Model)

    def ernie45_moe_sparse():
        from transformers import Ernie4_5_MoeConfig, Ernie4_5_MoeModel

        cfg = Ernie4_5_MoeConfig(
            **base, num_key_value_heads=2, intermediate_size=128,
            moe_intermediate_size=64, moe_k=2, moe_num_experts=4,
            moe_num_shared_experts=1, moe_layer_start_index=0,
            moe_layer_end_index=1, experts_implementation="batched_mm",
        )
        m = Ernie4_5_MoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def phimoe_sparse():
        from transformers import PhimoeConfig, PhimoeModel

        cfg = PhimoeConfig(
            **base, num_key_value_heads=2, intermediate_size=128,
            num_local_experts=4, num_experts_per_tok=2,
            experts_implementation="batched_mm",
        )
        m = PhimoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    return [
        ("glm4_moe_sparse", glm4_moe_sparse),
        ("exaone_moe_sparse", exaone_moe_sparse),
        ("solar_open_sparse", solar_open_sparse),
        ("deepseek_v2_sparse", deepseek_v2_sparse),
        ("mistral4_sparse", mistral4_sparse),
        ("ernie45_moe_sparse", ernie45_moe_sparse),
        ("phimoe_sparse", phimoe_sparse),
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
    print(f"\nX30 DECODER SWEEP cases={len(rows)} all_npu={passed} "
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