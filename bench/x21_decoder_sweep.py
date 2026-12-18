"""X21：decoder 类架构扫（bart_decoder / llama / qwen2 / qwen3 / mistral / opt + KV cache 形态）。

X20 把 encoder/patch 类结构扫到 5/6 单段全 NPU，留下的 X21 候选就是「decoder 形态」：
带 cross-attention 的 BartDecoder、GQA + RoPE 的 Llama/Qwen2/Qwen3/Mistral 单层、
用学习式绝对位置嵌入的 OPT，以及真实推理时的「past KV cache + 1 token」解码步。

这一轮在 decoder 上挖到 / 修掉的东西：

- Llama 的 ``@torch.no_grad()`` 在导出图里是 ``wrap_with_set_grad_enabled`` HOP：
  前端新增 ``_inline_grad_enabled_hops`` 把 HOP 内联，否则整模型被判成
  ``degraded: control_flow`` 全回退；
- transformers 5.x 的 packed-sequence 掩码链 ``diff(position_ids, prepend=...) →
  ne(1) → cumsum(-1) → index/eq``：新增 ``aten.diff.default`` lowering、把
  ``aten.cumsum`` 加入 ``_MASK_USERS`` 走 0/1 数值掩码通道；
- vpux 能力表没有 Sin/Cos：``sin``/``cos`` 改为象限归约 + 偶次多项式近似；
- Llama GQA(4q/2kv) 单段编译失败（VCL INVALID_ARGUMENT，vpux ``UnrollPermuteDMA``
  报 ``merged sub output shape [8, 16] is not equal to 3``）：用「按输出切断 + 剪死节点」
  把范围缩到 K 分支 ``Transpose → Slice → Multiply(-1 标量) → Concat`` 这条
  rotate_half 链；ir_export 的 ``_emit_neg`` 在输入来自 Slice 时改落
  ``Subtract(0, x)``（数值等价）后整段编译通过。

断言口径：全部 0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999 且
maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）。

用法：
    .\\.venv\\Scripts\\python.exe bench\\x21_decoder_sweep.py --json docs\\x21_decoder_sweep.json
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
    def _llama_cfg(n_layers: int):
        from transformers import LlamaConfig

        return LlamaConfig(
            vocab_size=128, hidden_size=64, num_hidden_layers=n_layers,
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
            max_position_embeddings=64, rms_norm_eps=1e-6,
        )

    def llama_l1():
        from transformers import LlamaModel

        m = LlamaModel(_llama_cfg(1))
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def llama_l2():
        from transformers import LlamaModel

        m = LlamaModel(_llama_cfg(2))
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def llama_kv_decode():
        """真实 decode 步：2 层、past KV 长度 8、新 token 1 个（DynamicCache 输入）。"""
        from transformers import LlamaModel
        from transformers.cache_utils import DynamicCache

        m = LlamaModel(_llama_cfg(2))
        _init(m)

        class _KV(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, ids, k0, v0, k1, v1):
                cache = DynamicCache(ddp_cache_data=[(k0, v0), (k1, v1)])
                return self.m(input_ids=ids, past_key_values=cache,
                              use_cache=False).last_hidden_state

        args = (
            torch.randint(0, 128, (1, 1)),
            torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16),
            torch.randn(1, 2, 8, 16), torch.randn(1, 2, 8, 16),
        )
        return _KV(m).eval(), args

    def bart_decoder():
        """带 cross-attention 的 decoder：encoder_hidden_states + encoder_attention_mask。"""
        from transformers import BartConfig
        from transformers.models.bart.modeling_bart import BartDecoder

        cfg = BartConfig(
            vocab_size=128, d_model=64, decoder_layers=2, decoder_attention_heads=4,
            decoder_ffn_dim=128, encoder_layers=1, encoder_attention_heads=4,
            encoder_ffn_dim=128, max_position_embeddings=64, decoder_start_token_id=0,
            pad_token_id=0, eos_token_id=1,
        )
        dec = BartDecoder(cfg)
        _init(dec)

        class _BW(torch.nn.Module):
            def __init__(self, dec):
                super().__init__()
                self.dec = dec

            def forward(self, ids, enc, enc_mask):
                return self.dec(
                    input_ids=ids, encoder_hidden_states=enc,
                    encoder_attention_mask=enc_mask, use_cache=False,
                ).last_hidden_state

        args = (
            torch.randint(0, 128, (1, 8)),
            torch.randn(1, 6, 64),
            torch.ones(1, 6, dtype=torch.long),
        )
        return _BW(dec).eval(), args

    def qwen2_l1():
        from transformers import Qwen2Config, Qwen2Model

        cfg = Qwen2Config(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            use_sliding_window=False,
        )
        m = Qwen2Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def qwen3_l1():
        from transformers import Qwen3Config, Qwen3Model

        cfg = Qwen3Config(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=64,
        )
        m = Qwen3Model(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def mistral_l1():
        from transformers import MistralConfig, MistralModel

        cfg = MistralConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            sliding_window=None,
        )
        m = MistralModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def opt_l1():
        """学习式绝对位置嵌入 + 另一套 attention 前向（无 RoPE）。"""
        from transformers import OPTConfig, OPTModel

        cfg = OPTConfig(
            vocab_size=128, hidden_size=64, ffn_dim=128, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=64, word_embed_proj_dim=64,
        )
        m = OPTModel(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    return [
        ("llama_l1", llama_l1),
        ("llama_l2", llama_l2),
        ("llama_kv_decode", llama_kv_decode),
        ("bart_decoder", bart_decoder),
        ("qwen2_l1", qwen2_l1),
        ("qwen3_l1", qwen3_l1),
        ("mistral_l1", mistral_l1),
        ("opt_l1", opt_l1),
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
    print(f"\nX21 DECODER SWEEP cases={len(rows)} all_npu={passed} "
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