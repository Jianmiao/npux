"""X37：状态空间 / 线性循环架构第三轮（Mamba2、RWKV、Zamba v1、RecurrentGemma）。

本轮探查与修复：
- Mamba2 / Zamba v1：配置 `use_mamba_kernels=False` 后前端 0 回退
  （Mamba2Config / ZambaConfig 早先的构造期校验问题已由显式层配置解决）；
- RWKV：`RwkvModel` 的 wkv CPU 回退用 Python 循环 `output[:, t] = ...` 写视图，
  导出为 `aten.copy_` 视图原地写。以前只对 GatedDeltaNet 做功能化，
  图里没有数据流消费者的 copy_ 会被死代码清理删掉，整个 wkv 分支被静默丢掉。
  新增 `_has_live_view_inplace_copy`：基张量被图内其它节点读取的视图 copy_
  才触发 `run_decompositions` 功能化（转为 select_scatter / slice_scatter）；
  cache 类死写保持原路径；
- RWKV 首次 eval 前向会 `_rescale_layers()` 对权重 `div_(1)`（前 6 层因子 2^0=1），
  导出留下 `aten.div_.Tensor(weight, 1)` 让 linear 权重不再是 lifted parameter。
  新增 `_fold_identity_inplace_param_ops` 折叠 `param.div_(1)` / `param.mul_(1)`；
- RWKV time_shift `ZeroPad2d((0, 0, 1, -1))` 导出负 padding：NPU Pad 直接吃负数
  会静默算错。`_lower_pad_common` 的 constant 分支支持负 padding：先 Slice 裁掉
  负 padding 部分，再对正 padding 发普通 Pad（全裁剪时只发 Slice）；
- RecurrentGemma：attention 掩码 `reset + (~reset) * multiplier` 中 `~reset` 乘以
  float 后相加，`aten.mul.Tensor` 补进 `_MASK_USERS`，bool 比较/取反链正确下沉为
  0/1 数值掩码；模型 `.float()` 统一把 HF 硬编码 bfloat16 的 `normalizer` buffer
  转成 float32（bf16→f32 无损），否则 bf16 标量 `to.dtype` 回退。

覆盖（hidden=64、seq=8、f16、weights normal_(0,0.05)）：
- mamba2_2layer、rwkv_seq8、zamba_v1_3layer
- recurrent_gemma_recurrent（2 层 recurrent）、recurrent_gemma_attn（3 层，含 attention 块）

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
    def wrap(model_cls, cfg_cls, cfg_kwargs, to_float=False):
        m = model_cls(cfg_cls(**cfg_kwargs))
        if to_float:
            m = m.float()
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def mamba2():
        from transformers import Mamba2Config, Mamba2Model

        return wrap(Mamba2Model, Mamba2Config, dict(
            vocab_size=128, hidden_size=64, state_size=16, num_hidden_layers=2,
            num_heads=8, head_dim=16, n_groups=2, expand=2, chunk_size=16,
            use_mamba_kernels=False,
        ))

    def rwkv():
        from transformers import RwkvConfig, RwkvModel

        return wrap(RwkvModel, RwkvConfig, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, context_length=64, attention_hidden_size=64,
        ))

    def zamba_v1():
        from transformers import ZambaConfig, ZambaModel

        return wrap(ZambaModel, ZambaConfig, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            layers_block_type=["mamba", "hybrid", "hybrid"],
            n_mamba_heads=4, mamba_d_state=16, mamba_expand=2, mamba_dt_rank=16,
            use_mamba_kernels=False, pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ))

    def recurrent_gemma(num_layers: int):
        from transformers import RecurrentGemmaConfig, RecurrentGemmaModel

        return wrap(RecurrentGemmaModel, RecurrentGemmaConfig, dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=num_layers, num_attention_heads=4, num_key_value_heads=2,
            lru_width=64, head_dim=16, conv1d_width=4, attention_window_size=16,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        ), to_float=True)

    return [
        ("mamba2_2layer", mamba2),
        ("rwkv_seq8", rwkv),
        ("zamba_v1_3layer", zamba_v1),
        ("recurrent_gemma_recurrent", lambda: recurrent_gemma(2)),
        ("recurrent_gemma_attn", lambda: recurrent_gemma(3)),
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
    print(f"\nX37 state-space cases={len(rows)} all_npu={passed} "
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