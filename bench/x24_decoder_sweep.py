"""X24：decoder 类架构第四轮（现代 dense decoder 12+ 家族）。

X21~X23 已覆盖 Llama/Qwen2/Qwen3/Mistral/Gemma/Gemma2/GPT-NeoX/Phi/Cohere/
StableLM/Falcon/GPTBigCode/Persimmon/OLMo/OLMo2/BLOOM/GPT-J/MPT 等 32 个架构；
X24 继续覆盖 2024~2025 主流 dense decoder 的小尺寸写法差异，新增 ``expm1``
lowering（Apertus 激活/门控链）并把适配配置固化为可复跑基准：

- ``phi3`` / ``smollm3`` / ``hunyuan_dense`` / ``exaone4``：需把 pad/eos/bos
  收进小词表；``hunyuan_dense`` 需显式 ``head_dim=16``；``exaone4`` 用
  ``num_key_value_heads=4``（GQA kv=2 会触发 vpux ``UnrollPermuteDMA`` 编译限制，
  已记录在 docs，不在本基准内）；
- ``starcoder2`` / ``cohere2`` / ``granite`` / ``olmo3`` / ``gemma3_text`` /
  ``seedoss`` / ``apertus`` / ``arcee`` / ``ernie45`` / ``jais2``：默认小配置；
  ``seedoss`` 显式 ``num_key_value_heads=2``；
- 另有探明但未纳入的架构：``glm4`` 在 kv=2 时同样触发 vpux
  ``UnrollPermuteDMA`` 编译限制，kv=4 可编译但 f16 数值 cos 0.9965/maxabs 0.021
  不达验收线（interleaved RoPE 精度待攻坚）；``qwen2_moe`` 的 MoE 路由链
  （topk indices / argsort / histc / grouped_mm 动态分组）尚不支持，见 docs。

断言口径：全部 0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999 且
maxabs ≤ 1e-2（或相对 ref 峰值 ≤ 1e-2）。

用法：
    .\\.venv\\Scripts\\python.exe bench\\x24_decoder_sweep.py --json docs\\x24_decoder_sweep.json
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
    base = dict(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4,
        max_position_embeddings=64,
    )
    small_ids = dict(pad_token_id=0, eos_token_id=1, bos_token_id=2)

    def _make(cc_name, mm_name, **kw):
        import transformers as tr

        cfg = getattr(tr, cc_name)(**base, **kw)
        m = getattr(tr, mm_name)(cfg)
        _init(m)
        return _LastHidden(m).eval(), (torch.randint(0, 128, (1, 8)),)

    def phi3():
        return _make("Phi3Config", "Phi3Model", **small_ids)

    def starcoder2():
        return _make("Starcoder2Config", "Starcoder2Model")

    def cohere2():
        return _make("Cohere2Config", "Cohere2Model")

    def granite():
        return _make("GraniteConfig", "GraniteModel")

    def olmo3():
        return _make("Olmo3Config", "Olmo3Model")

    def gemma3_text():
        return _make("Gemma3TextConfig", "Gemma3TextModel", head_dim=16)

    def smollm3():
        return _make("SmolLM3Config", "SmolLM3Model", **small_ids)

    def seedoss():
        return _make("SeedOssConfig", "SeedOssModel", num_key_value_heads=2)

    def apertus():
        return _make("ApertusConfig", "ApertusModel")

    def arcee():
        return _make("ArceeConfig", "ArceeModel")

    def ernie45():
        return _make("Ernie4_5Config", "Ernie4_5Model")

    def jais2():
        return _make("Jais2Config", "Jais2Model")

    def hunyuan_dense():
        return _make("HunYuanDenseV1Config", "HunYuanDenseV1Model",
                     head_dim=16, **small_ids)

    def exaone4():
        # kv=2 触发 vpux UnrollPermuteDMA 编译限制，这里用无 GQA 配置验证架构其余部分
        return _make("Exaone4Config", "Exaone4Model",
                     num_key_value_heads=4, **small_ids)

    return [
        ("phi3", phi3),
        ("starcoder2", starcoder2),
        ("cohere2", cohere2),
        ("granite", granite),
        ("olmo3", olmo3),
        ("gemma3_text", gemma3_text),
        ("smollm3", smollm3),
        ("seedoss", seedoss),
        ("apertus", apertus),
        ("arcee", arcee),
        ("ernie45", ernie45),
        ("jais2", jais2),
        ("hunyuan_dense", hunyuan_dense),
        ("exaone4", exaone4),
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
    print(f"\nX24 DECODER SWEEP cases={len(rows)} all_npu={passed} "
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