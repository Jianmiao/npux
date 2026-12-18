"""X25：GQA 2 头 UnrollPermuteDMA 修复（Exaone4 GQA）+ 静态 RoPE 表折叠（GLM4）。

X24 记录了两个 vpux 编译器限制：
- Exaone4 GQA（num_key_value_heads=2）：`Expand(1D权重) → Mul` 被 vpux 融进
  `UnrollPermuteDMA` 子输出而编译失败；
- GLM4 GQA（kv=2）除同类问题外，K/Q interleaved RoPE 走 `Slice→Neg→Stack→Flatten
  →Expand→Mul→Add→Concat`，其中的 Expand+Mul 同样触发该 pass。

X25 新增两个 IR pass：
- `npux/ir/expand_broadcast.py`：把「一侧已是完整目标形状、另一侧只沿 size-1 维
  或 1D 尾部广播」的 Expand+二元算子简化为直接 numpy 自动广播；
- `npux/ir/trig_fold.py`：静态位置链（inv_freq × arange → cos/sin）整条折叠成 f32
  常量表，既消掉 ~98 个 f16 多项式算子，也避免 f16 现场算三角的精度损失。

本基准验证：
- `exaone4_gqa`：kv=2 GQA，0 回退单段全 NPU、0 compile_errors；
- `glm4`：head_dim=16、kv=2 GQA，0 回退单段全 NPU、0 compile_errors。

断言口径：全部 0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999 且
maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）。

用法：
    .\\.venv\\Scripts\\python.exe bench\\x25_decoder_sweep.py --json docs\\x25_decoder_sweep.json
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
    )
    small_ids = dict(pad_token_id=0, eos_token_id=1, bos_token_id=2)

    def exaone4_gqa():
        from transformers import Exaone4Config, Exaone4Model

        cfg = Exaone4Config(**base, num_key_value_heads=2, **small_ids)
        m = Exaone4Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def glm4():
        from transformers import Glm4Config, Glm4Model

        # 微型配置按 hidden/heads 显式给 head_dim=16（与真实 GLM4 的 hidden/heads
        # 关系一致；config 默认 128 是给 4096 hidden/32 heads 的）
        cfg = Glm4Config(**base, num_key_value_heads=2, head_dim=16, **small_ids)
        m = Glm4Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    return [
        ("exaone4_gqa", exaone4_gqa),
        ("glm4", glm4),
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
            print(f"[NG] {name:16s} export 失败: {type(exc).__name__}: {exc}", flush=True)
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
            f"[{'OK' if ok else 'NG'}] {name:16s} fallback={len(fb):3d} segs={len(segs)} "
            f"nodes={sum(n for _, n in segs):4d} graph_ops={graph_ops} "
            f"cos={cos:.7f} maxabs={maxabs:.2e} {run_ms:.0f}ms"
            + (f" errs={list(errs)[:1]}" if errs else ""),
            flush=True,
        )

    passed = sum(1 for r in rows if r["ok"])
    print(f"\nX25 DECODER SWEEP cases={len(rows)} all_npu={passed} "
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