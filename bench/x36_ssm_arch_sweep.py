"""X36：SSM / 混合架构第二轮（Mamba、FalconMamba、Bamba、FalconH1、NemotronH、OlmoHybrid）。

探查结论：
- Bamba / FalconH1 / NemotronH / OlmoHybrid 前端本来就是 0 回退，只需编译+数值验证；
- 纯 Mamba / FalconMamba 默认 `use_associative_scan=True` 会在导出图里留下
  `torch.associative_scan(..., combine_mode="generic")` 的 functorch vmap 管线
  `_add_batch_dim` / `_remove_batch_dim`（以及 `movedim.int`），这不是普通 ATen
  前向算子，且导出图脱离 vmap 上下文在 PyTorch 侧也无法直接执行；
  配置 `use_associative_scan=False` 后走静态展开的 sequential scan，前端 0 回退；
- 另外补上 `aten.movedim.int` / `movedim.intlist` lowering（统一折叠为 Transpose），
  长尾布局算子覆盖 +2（注册表 356→358），不再依赖 vmap 导出才会出现该节点。

覆盖（hidden=64、seq=8、f16、weights normal_(0,0.05)）：
- bamba_attn_mamba / bamba_mamba_attn / bamba_mamba_only
- falcon_h1（parallel hybrid）
- nemotron_mamba_attn / nemotron_mamba_only
- olmo_hybrid_linear_full（HF 架构校验要求 linear 与 full attention 混合，全 linear/全 full 都不合法）
- mamba_seq8 / falcon_mamba_seq8（use_associative_scan=False）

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
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
        max_position_embeddings=64, attention_dropout=0.0,
    )
    mamba_base = dict(
        mamba_n_heads=8, mamba_d_head=16, mamba_n_groups=2,
        mamba_d_state=16, mamba_d_conv=4, mamba_expand=2,
        mamba_chunk_size=16,
    )
    attn = dict(num_attention_heads=4, num_key_value_heads=2)

    def wrap(cfg_cls, model_cls, cfg_kwargs):
        m = model_cls(cfg_cls(**cfg_kwargs))
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def bamba(attn_layers):
        from transformers import BambaConfig, BambaModel

        return wrap(BambaConfig, BambaModel, dict(
            **base, **attn, **mamba_base,
            num_hidden_layers=2, attn_layer_indices=attn_layers,
        ))

    def falcon_h1():
        from transformers import FalconH1Config, FalconH1Model

        return wrap(FalconH1Config, FalconH1Model, dict(
            **base, **attn,
            num_hidden_layers=2, mamba_d_ssm=128,
            mamba_n_heads=4, mamba_d_head=32, mamba_n_groups=2,
            mamba_d_state=16, mamba_d_conv=4, mamba_expand=2,
            mamba_chunk_size=16,
        ))

    def nemotron_h(blocks):
        from transformers import NemotronHConfig, NemotronHModel

        return wrap(NemotronHConfig, NemotronHModel, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=len(blocks), layers_block_type=blocks,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=64, attention_dropout=0.0,
            use_mamba_kernels=False,
            ssm_state_size=16, mamba_num_heads=8, mamba_head_dim=16,
            n_groups=2, conv_kernel=4, expand=2, chunk_size=16,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ))

    def olmo_hybrid(layer_types):
        from transformers import OlmoHybridConfig, OlmoHybridModel

        return wrap(OlmoHybridConfig, OlmoHybridModel, dict(
            **base, **attn,
            num_hidden_layers=len(layer_types), layer_types=layer_types,
            linear_num_key_heads=4, linear_num_value_heads=4,
            linear_key_head_dim=16, linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
        ))

    def mamba():
        from transformers import MambaConfig, MambaModel

        return wrap(MambaConfig, MambaModel, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, use_associative_scan=False,
        ))

    def falcon_mamba():
        from transformers import FalconMambaConfig, FalconMambaModel

        return wrap(FalconMambaConfig, FalconMambaModel, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, use_associative_scan=False,
        ))

    return [
        ("bamba_attn_mamba", lambda: bamba([0])),
        ("bamba_mamba_attn", lambda: bamba([1])),
        ("bamba_mamba_only", lambda: bamba([])),
        ("falcon_h1", falcon_h1),
        ("nemotron_mamba_attn", lambda: nemotron_h(["mamba", "attention"])),
        ("nemotron_mamba_only", lambda: nemotron_h(["mamba", "mamba"])),
        ("olmo_hybrid_linear_full", lambda: olmo_hybrid(["linear_attention", "full_attention"])),
        ("mamba_seq8", mamba),
        ("falcon_mamba_seq8", falcon_mamba),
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
    print(f"\nX36 SSM cases={len(rows)} all_npu={passed} "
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