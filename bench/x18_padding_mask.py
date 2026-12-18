"""X18：显式 padding attention_mask 的整条 bool 掩码链下沉探针。

X17 的 BERT 用例只喂 ``input_ids``（transformers 自己造全 1 mask）。真实推理几乎都会
传 ``attention_mask``，而 transformers 拿到显式 mask 后会走一条完全不同的图：

    to(am, bool) → new_ones() → ge(arange, 0) → to(bool) → and → index(to, [i0, i1])
    → to(bool) → and → expand → sdpa(attn_mask=...)

其中 ``index`` 是 ``am[:, None, None, :]`` 这种广播取值的导出形态，索引全是 arange
常量。这里度量：整图是否 0 回退、单段全 NPU、数值是否对得上，并且**掩码真的起作用**
（同一批 id、只改 mask，输出必须明显不同）。

用法：
    .\\.venv\\Scripts\\python.exe bench\\x18_padding_mask.py --json docs\\x18_padding_mask.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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


def _bert_bundle():
    from transformers import BertConfig, BertModel

    cfg = BertConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        type_vocab_size=2,
    )

    class Wrap(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.m = model

        def forward(self, ids, am):
            return self.m(input_ids=ids, attention_mask=am).last_hidden_state

    model = BertModel(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05)
        model.embeddings.word_embeddings.weight.normal_(0.0, 1.0)
    return Wrap(model).eval()


def _masked_attention():
    """把 BERT 的掩码链单独抠出来：am → (bool → and → expand) → sdpa。"""
    import torch.nn.functional as F

    class Attn(torch.nn.Module):
        def forward(self, q, k, v, am):
            m = torch.ones(1, 1, 16, 1, dtype=torch.bool) & am[:, None, None, :].to(torch.bool)
            m = m.expand(q.shape[0], 1, q.shape[2], k.shape[2])
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=0.25)

    return Attn().eval()


def build_cases():
    def bert_right_pad():
        ids = torch.randint(0, 128, (2, 16))
        am = torch.ones(2, 16, dtype=torch.long)
        am[1, 1:] = 0
        return _bert_bundle(), (ids, am), (ids, torch.ones_like(am))

    def bert_left_pad():
        ids = torch.randint(0, 128, (2, 16))
        am = torch.ones(2, 16, dtype=torch.long)
        am[0, :9] = 0
        return _bert_bundle(), (ids, am), (ids, torch.ones_like(am))

    def attn_mask():
        q = torch.randn(2, 4, 16, 16)
        k = torch.randn(2, 4, 16, 16)
        v = torch.randn(2, 4, 16, 16)
        am = torch.ones(2, 16, dtype=torch.long)
        am[1, 12:] = 0
        return _masked_attention(), (q, k, v, am), None

    return [
        ("bert_tiny_right_pad", bert_right_pad, 1e-2),
        ("bert_tiny_left_pad", bert_left_pad, 1e-2),
        ("masked_attention", attn_mask, 1e-2),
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
    for name, ctor, tol in build_cases():
        if args.only and args.only != name:
            continue
        module, call_args, unmasked_args = ctor()
        with torch.no_grad():
            ref = module(*call_args)
            ref_unmasked = module(*unmasked_args) if unmasked_args is not None else None

        t0 = time.time()
        runner = TorchExportRunner.from_module(
            module, call_args, backend=backend, dtype="float16", fallback_device="cpu"
        )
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
        # 掩码真的生效：同一批 id、只把 mask 换成全 1，输出必须不一样
        mask_effect = None
        if ref_unmasked is not None:
            mask_effect = float((ref.float() - ref_unmasked.float()).abs().max())
        ok = (
            not fb
            and not errs
            and len(segs) == 1
            and cos >= 0.9999
            and (maxabs <= tol or rel <= tol)
            and (mask_effect is None or mask_effect > maxabs)
        )
        rows.append({
            "name": name,
            "fallback": len(fb),
            "fallback_nodes": fb,
            "segments": segs,
            "compile_errors": {str(k): v.splitlines()[0] for k, v in errs.items()},
            "cos": cos,
            "maxabs": maxabs,
            "rel": rel,
            "mask_effect": mask_effect,
            "compile_run_ms": round(run_ms, 1),
            "ok": ok,
        })
        print(
            f"[{'OK' if ok else 'NG'}] {name:22s} fallback={len(fb):2d} segs={len(segs)} "
            f"cos={cos:.7f} maxabs={maxabs:.2e} mask_effect={mask_effect if mask_effect is None else f'{mask_effect:.2e}'} "
            f"compile+run={run_ms:.0f}ms"
            + (f" errs={list(errs)[:1]}" if errs else "")
        )

    passed = sum(1 for r in rows if r["ok"])
    print(f"\nX18 PADDING MASK cases={len(rows)} all_npu={passed} "
          f"coverage={100.0 * passed / max(1, len(rows)):.1f}%")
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