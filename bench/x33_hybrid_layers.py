"""X33：混合层（linear/full、conv/full）整模型全 NPU。

X32 打通了 Qwen3-Next / Qwen3.5-MoE 的单层 `linear_attention` 后，两层混合图
仍有两类回退：
- `full_attention` 的掩码/位置链把 int64 索引 Cast 到 float32，`_lower_cast`
  只放行 f32<->f16；
- 导出图里的 `slice_scatter` 带 `step=3`（且 `end` 可超过 dim_size，按
  slice 语义钳位后实际只选 1 个或 0 个位置），旧 lowering 仅支持 step=1。

本轮修复：
- `_lower_cast` 增加 int64/int32 -> float32/float16（IR 在 f16 编译时仍按
  weight dtype 统一到 f16）。
- `_lower_slice_scatter` 用 `slice(start, end, step).indices(dim_size)` 的
  Python/torch 切片语义生成静态 indices，支持任意 step 与越界钳位，仍落为
  单条 ScatterNDUpdate（空选择退化为同形 copy）。

覆盖（hidden=64、seq=8、f16、weights normal_(0,0.05)）：
- qwen3_next_hybrid2 / qwen3_5_moe_hybrid2：linear_attention + full_attention 2 层；
- lfm2_hybrid2 / lfm2_moe_hybrid2：conv + full_attention 2 层；
- qwen3_next_linear_seq16：单层 linear_attention、seq=16（更长 UT 展开）。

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
        vocab_size=128, hidden_size=64,
        num_attention_heads=4, max_position_embeddings=64,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )
    qwen_lin = dict(
        num_key_value_heads=2, head_dim=16,
        linear_conv_kernel_dim=4, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=2, intermediate_size=128,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
        num_experts_per_tok=2, num_experts=4,
        experts_implementation="batched_mm",
    )
    lfm_base = dict(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )

    def qwen3_next_hybrid2():
        from transformers import Qwen3NextConfig, Qwen3NextModel

        cfg = Qwen3NextConfig(
            **base, **qwen_lin, num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            decoder_sparse_step=1,
        )
        m = Qwen3NextModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def qwen3_5_moe_hybrid2():
        from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel

        cfg = Qwen3_5MoeTextConfig(
            **base, **qwen_lin, num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
        )
        m = Qwen3_5MoeTextModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def lfm2_hybrid2():
        from transformers import Lfm2Config, Lfm2Model

        cfg = Lfm2Config(
            **lfm_base, num_hidden_layers=2,
            layer_types=["conv", "full_attention"],
        )
        m = Lfm2Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def lfm2_moe_hybrid2():
        from transformers import Lfm2MoeConfig, Lfm2MoeModel

        cfg = Lfm2MoeConfig(
            **lfm_base, num_hidden_layers=2,
            layer_types=["conv", "full_attention"],
            num_experts=4, num_experts_per_tok=2,
        )
        m = Lfm2MoeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def qwen3_next_linear_seq16():
        from transformers import Qwen3NextConfig, Qwen3NextModel

        cfg = Qwen3NextConfig(
            **base, **qwen_lin, num_hidden_layers=1,
            layer_types=["linear_attention"], decoder_sparse_step=1,
        )
        m = Qwen3NextModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 16)),)

    return [
        ("qwen3_next_hybrid2", qwen3_next_hybrid2),
        ("qwen3_5_moe_hybrid2", qwen3_5_moe_hybrid2),
        ("lfm2_hybrid2", lfm2_hybrid2),
        ("lfm2_moe_hybrid2", lfm2_moe_hybrid2),
        ("qwen3_next_linear_seq16", qwen3_next_linear_seq16),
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
            f"[{'OK' if ok else 'NG'}] {name:24s} fallback={len(fb):3d} segs={len(segs)} "
            f"nodes={sum(n for _, n in segs):4d} graph_ops={graph_ops} "
            f"cos={cos:.7f} maxabs={maxabs:.2e} rel={rel:.3e} {run_ms:.0f}ms"
            + (f" errs={list(errs)[:1]}" if errs else ""),
            flush=True,
        )

    passed = sum(1 for r in rows if r.get("ok"))
    print(f"\nX33 HYBRID cases={len(rows)} all_npu={passed} "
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