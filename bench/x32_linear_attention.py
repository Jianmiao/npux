"""X32：Qwen3-Next / Qwen3.5-MoE 的 linear_attention（GatedDeltaNet）整层全 NPU。

本轮把 Qwen3-Next 与 Qwen3.5-MoE 的 `linear_attention` 层（GatedDeltaNet +
routed/shared MoE MLP）整层下沉并做 NPU 数值验收。核心修复：

- torch.export 的功能化把 `attn[..., i, :i] = ...` 原地写改写成
  `select_scatter` / `slice_scatter` / `copy`；新增三者 lowering。
  `slice_scatter` / `select_scatter` 落成单条 ScatterNDUpdate（静态 indices），
  避免展开成几十轮 Slice+Reshape+Concat 把 IR 撑爆。
- 导出期死代码清理保留 `aten.<op>_` 原地写节点；视图 copy_ 通过
  `ep.run_decompositions(decomp_table={})` 功能化，不再静默丢写语义。
- 导出期把 GatedDeltaNet 的 chunk_size 自适应到 seq_len（2 的幂，上限 64）：
  短序列不再补零到 64 展开 63 轮 UT 逆循环，绕开 VPUX 整图
  `TileActShaveKernelTask` 编译失败。
- IR 导出对 rank≥4 同形逐元素 Add 做 1D 展平，绕开 VPUX 在
  shape=[1,2,1,8,1] 等布局上 Add 算错元素的问题（CPU-IR 与 FX 一致）。
- 补 depthwise conv1d / eye / copy / slice_scatter / select_scatter lowering，
  ScatterND 标定写入 `bench/x7_op_calib.json`。

覆盖（均 1 层、hidden=64、seq=8、f16、weights normal_(0,0.05)、
`experts_implementation="batched_mm"`）：
qwen3_next_linear / qwen3_5_moe_linear。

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
        num_hidden_layers=1, num_attention_heads=4,
        max_position_embeddings=64,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )
    lin = dict(
        num_key_value_heads=2, head_dim=16,
        linear_conv_kernel_dim=4, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=2, intermediate_size=128,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
        num_experts_per_tok=2, num_experts=4,
        layer_types=["linear_attention"],
        experts_implementation="batched_mm",
    )

    def qwen3_next_linear():
        from transformers import Qwen3NextConfig, Qwen3NextModel

        cfg = Qwen3NextConfig(**base, **lin, decoder_sparse_step=1)
        m = Qwen3NextModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def qwen3_5_moe_linear():
        from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel

        cfg = Qwen3_5MoeTextConfig(**base, **lin)
        m = Qwen3_5MoeTextModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    return [
        ("qwen3_next_linear", qwen3_next_linear),
        ("qwen3_5_moe_linear", qwen3_5_moe_linear),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    from npux.backends.npu import NpuBackend
    from npux.frontend.torch_export import TorchExportRunner
    from collections import Counter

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
            f"[{'OK' if ok else 'NG'}] {name:22s} fallback={len(fb):3d} segs={len(segs)} "
            f"nodes={sum(n for _, n in segs):4d} graph_ops={graph_ops} "
            f"cos={cos:.7f} maxabs={maxabs:.2e} rel={rel:.3e} {run_ms:.0f}ms"
            + (f" errs={list(errs)[:1]}" if errs else ""),
            flush=True,
        )

    passed = sum(1 for r in rows if r.get("ok"))
    print(f"\nX32 LINEAR ATTENTION cases={len(rows)} all_npu={passed} "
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