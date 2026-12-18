"""X23：decoder 类架构第三轮（Falcon 变体 / GPTBigCode / Persimmon / OLMo / OLMo2 / BLOOM / GPT-J / MPT / Gemma2）。

X21/X22 已把 Llama/Qwen2/Qwen3/Mistral/Gemma/GPT-NeoX/Phi/Cohere/StableLM/Falcon 搬到
单段全 NPU；X23 继续扫 decoder 家族中写法差异最大的剩余主流架构，顺带把 f16 数值行为
（标量溢出、to(bool) 语义、小激活 RMSNorm 精度）补齐：

- ``falcon_mqa`` / ``falcon_nd`` / ``falcon_alibi``：Falcon 的 MQA、
  ``new_decoder_architecture=True``（GQA）、ALiBi 三种变体；覆盖 ``index.Tensor``
  的 None 占位（``x[:, None, :]``）、``broadcast_to`` 别名、``flatten`` 中间维合并、
  以及 bf16 常量子图折叠（ALiBi 系数）；
- ``gpt_bigcode``：多查询注意力 + 无位置编码；
- ``persimmon``：Persimmon（类 GPT-J/LLaMA 混合写法）；
- ``olmo``：OLMo（非门控 MLP + LayerNorm + RoPE）；
- ``olmo2``：OLMo2（post-norm + QK-norm，小初始化下 RMSNorm 方差落 f16 次正规区，
  依赖 ``rmsnorm_scale`` 幂次缩放重写补精度）；
- ``bloom``：BLOOM（ALiBi + LayerNorm + GELU）；
- ``gptj``：GPT-J（并行 attention/MLP + 按 rank 扩展的 ``repeat``）；
- ``mpt``：MPT（``pow.Scalar``、f16 安全标量常量、``to(bool)`` 数值化掩码）；
- ``gemma2``：Gemma2（embedding 乘 sqrt(hidden) + 软滑窗掩码死分支 DCE + GeGLU）。

断言口径：全部 0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999 且
maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）。

用法：
    .\\.venv\\Scripts\\python.exe bench\\x23_decoder_sweep.py --json docs\\x23_decoder_sweep.json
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
    def _falcon(**kw):
        from transformers import FalconConfig, FalconModel

        cfg = FalconConfig(
            vocab_size=128, hidden_size=64, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=64, **kw,
        )
        m = FalconModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def falcon_mqa():
        return _falcon(multi_query=True)

    def falcon_nd():
        return _falcon(new_decoder_architecture=True, num_kv_heads=2)

    def falcon_alibi():
        return _falcon(alibi=True)

    def gpt_bigcode_l1():
        from transformers import GPTBigCodeConfig, GPTBigCodeModel

        cfg = GPTBigCodeConfig(
            vocab_size=128, n_embd=64, n_layer=1, n_head=4,
            n_positions=64, multi_query=True,
        )
        m = GPTBigCodeModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def persimmon_l1():
        from transformers import PersimmonConfig, PersimmonModel

        cfg = PersimmonConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4,
            max_position_embeddings=64,
        )
        m = PersimmonModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def olmo_l1():
        from transformers import OlmoConfig, OlmoModel

        cfg = OlmoConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4,
            max_position_embeddings=64,
        )
        m = OlmoModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def olmo2_l1():
        from transformers import Olmo2Config, Olmo2Model

        cfg = Olmo2Config(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4,
            max_position_embeddings=64,
        )
        m = Olmo2Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def bloom_l1():
        from transformers import BloomConfig, BloomModel

        cfg = BloomConfig(
            vocab_size=128, hidden_size=64, n_layer=1, n_head=4,
            seq_length=64,
        )
        m = BloomModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def gptj_l1():
        from transformers import GPTJConfig, GPTJModel

        cfg = GPTJConfig(
            vocab_size=128, hidden_size=64, n_layer=1, n_head=4,
            rotary_dim=16, max_position_embeddings=64,
        )
        m = GPTJModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def mpt_l1():
        from transformers import MptConfig, MptModel

        cfg = MptConfig(
            vocab_size=128, d_model=64, n_layers=1, n_heads=4,
            max_seq_len=64, expansion_ratio=2,
            attn_config={"attn_impl": "torch", "clip_qkv": None},
            no_bias=True,
        )
        m = MptModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def gemma2_l1():
        from transformers import Gemma2Config, Gemma2Model

        cfg = Gemma2Config(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=64,
        )
        m = Gemma2Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    return [
        ("falcon_mqa", falcon_mqa),
        ("falcon_nd", falcon_nd),
        ("falcon_alibi", falcon_alibi),
        ("gpt_bigcode_l1", gpt_bigcode_l1),
        ("persimmon_l1", persimmon_l1),
        ("olmo_l1", olmo_l1),
        ("olmo2_l1", olmo2_l1),
        ("bloom_l1", bloom_l1),
        ("gptj_l1", gptj_l1),
        ("mpt_l1", mpt_l1),
        ("gemma2_l1", gemma2_l1),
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
    print(f"\nX23 DECODER SWEEP cases={len(rows)} all_npu={passed} "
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