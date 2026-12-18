"""X22：decoder 类架构第二轮（Gemma / GPT-NeoX / Phi / Cohere / StableLM / Falcon）。

X21 覆盖了 Llama/Qwen2/Qwen3/Mistral/OPT/BartDecoder 八例，并清掉了运行时整数索引
下沉前的诊断；X22 继续把 decoder 家族里前向写法差得最远的六个搬上单段全 NPU：

- ``gemma``：GeGLU + 缩放 embedding + GQA；
- ``gpt_neox``：经典 GPT-NeoX（LayerNorm + 学习式/旋转混合位置）；
- ``phi``：部分 RoPE（partial_rotary_factor=0.5）+ 混入 MLP；
- ``cohere``：类 Llama 的 RoPE + GQA（不同 RMSNorm/attention 写法）；
- ``stablelm``：StableLM 同族；
- ``falcon``：权重按 [in, out] 存（``F.linear(x, w.T)`` → ``aten.numpy_T``），
  且 ``create_causal_mask`` 无条件传 ``and_mask_function``，transformers 5.x 会走
  ``torch.vmap`` 分支，导出图里留下 functorch 节点。X22 的处理：
  - 导出期 ``_force_no_vmap_masks`` 上下文临时把掩码构造强制 ``use_vmap=False``
    （静态 shape 下掩码函数按广播语义成立，实测与 eager 逐位一致），导出后立刻还原；
  - 非 vmap 掩码链里 ``torch.tensor(True)`` 是常量 bool 的 ``lift_fresh_copy``：
    把 ``lift_fresh_copy`` / ``detach_`` 加入 ``_MASK_USERS``，数值掩码模式下常量
    True 内联成 0/1 浮点常量；
  - 新增 ``aten.numpy_T`` lowering（按维逆序 Transpose）。

断言口径：全部 0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999 且
maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）。

用法：
    .\\.venv\\Scripts\\python.exe bench\\x22_decoder_sweep.py --json docs\\x22_decoder_sweep.json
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
    """只取 ``last_hidden_state``：HF 返回对象带 cache/attentions，不能直接比。"""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids):
        return self.m(input_ids=ids, use_cache=False).last_hidden_state


def build_cases():
    def gemma_l1():
        from transformers import GemmaConfig, GemmaModel

        cfg = GemmaConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=64,
        )
        m = GemmaModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def gpt_neox_l1():
        from transformers import GPTNeoXConfig, GPTNeoXModel

        cfg = GPTNeoXConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=64,
        )
        m = GPTNeoXModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def phi_l1():
        from transformers import PhiConfig, PhiModel

        cfg = PhiConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=64, partial_rotary_factor=0.5,
        )
        m = PhiModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def cohere_l1():
        from transformers import CohereConfig, CohereModel

        cfg = CohereConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        )
        m = CohereModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def stablelm_l1():
        from transformers import StableLmConfig, StableLmModel

        cfg = StableLmConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        )
        m = StableLmModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def falcon_l1():
        from transformers import FalconConfig, FalconModel

        cfg = FalconConfig(
            vocab_size=128, hidden_size=64, num_hidden_layers=1, num_attention_heads=4,
            new_decoder_architecture=False, multi_query=False, max_position_embeddings=64,
        )
        m = FalconModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    return [
        ("gemma_l1", gemma_l1),
        ("gpt_neox_l1", gpt_neox_l1),
        ("phi_l1", phi_l1),
        ("cohere_l1", cohere_l1),
        ("stablelm_l1", stablelm_l1),
        ("falcon_l1", falcon_l1),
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
        except Exception as exc:  # 导出期失败也算一条结果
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
            "segments": segs,
            "compile_errors": {str(k): v.splitlines()[0] for k, v in errs.items()},
            "cos": cos, "maxabs": maxabs, "rel": rel,
            "compile_run_ms": round(run_ms, 1),
        })
        print(
            f"[{'OK' if ok else 'NG'}] {name:16s} fallback={len(fb):3d} segs={len(segs)} "
            f"nodes={sum(n for _, n in segs):4d} cos={cos:.7f} maxabs={maxabs:.2e} "
            f"{run_ms:.0f}ms" + (f" errs={list(errs)[:1]}" if errs else ""),
            flush=True,
        )
        if fb:
            print(f"     fb={fb[:8]}", flush=True)

    passed = sum(1 for r in rows if r["ok"])
    print(f"\nX22 DECODER SWEEP cases={len(rows)} all_npu={passed} "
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