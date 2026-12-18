"""X17：真实第三方模型（torchvision / transformers）整网全 NPU 探针。

和 X13/X14 不同，这里不构造「代表一个算子」或「代表一个 block」的小模块，而是直接拿
别人写好的、线上真在跑的模型：ResNet18、MobileNetV3-Small、BERT（transformers 实现）。
度量口径只有一个——**整张图有几个节点掉回 PyTorch**，以及整网数值对不对。

用法：
    .\\.venv\\Scripts\\python.exe bench\\x17_real_models.py --json docs\\x17_real_models.json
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


def _bert_tiny():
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

        def forward(self, ids):
            return self.m(input_ids=ids).last_hidden_state

    return Wrap(BertModel(cfg)).eval()


def _randomize(module, scale: float = 0.05):
    """给未训练模型填正常量级的随机权重。

    ``weights=None`` 的 torchvision 模型默认 BN running stats 全 0、分类头初始化很小，
    整网输出会塌到 1e-9 量级——那样 cos 对拍没有意义（0/0）。这里统一重填一遍，
    让数值落在正常动态范围里。
    """
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.running_mean.normal_(0.0, 0.1)
                m.running_var.fill_(1.0)
                if m.weight is not None:
                    m.weight.normal_(1.0, 0.05)
                if m.bias is not None:
                    m.bias.normal_(0.0, 0.05)
            elif getattr(m, "weight", None) is not None and m.weight.is_floating_point():
                m.weight.normal_(0.0, scale)
                if getattr(m, "bias", None) is not None:
                    m.bias.normal_(0.0, scale)
    return module


def build_cases():
    import torchvision

    return [
        ("resnet18", lambda: torchvision.models.resnet18(weights=None).eval(),
         lambda: (torch.randn(1, 3, 64, 64),), 1e-2),
        ("mobilenet_v3_small", lambda: torchvision.models.mobilenet_v3_small(weights=None).eval(),
         lambda: (torch.randn(1, 3, 64, 64),), 1e-2),
        ("bert_tiny", _bert_tiny,
         lambda: (torch.randint(0, 128, (2, 16)),), 1e-2),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    from npux.backends.npu import NpuBackend
    from npux.frontend.torch_export import TorchExportRunner, partition_exported

    backend = NpuBackend()
    if not backend.available():
        print("NPU 不可用")
        return 2

    rows = []
    for name, ctor, mk_args, tol in build_cases():
        if args.only and args.only != name:
            continue
        module = _randomize(ctor())
        call_args = mk_args()
        with torch.no_grad():
            ref = module(*call_args)
        ep = torch.export.export(module, call_args, strict=False)
        targets = {n.name: str(n.target) for n in ep.graph.nodes}
        t0 = time.time()
        plan = partition_exported(ep, backend=backend, cost_aware=False)
        part_ms = (time.time() - t0) * 1000.0
        fb_targets = sorted({targets.get(n, n) for n in plan.fallback_nodes})
        total_nodes = sum(1 for n in ep.graph.nodes if n.op == "call_function")

        t0 = time.time()
        runner = TorchExportRunner.from_module(
            module, call_args, backend=backend, fallback_device="cpu"
        )
        try:
            runner.compile()
            out = runner.run(*call_args)
            run_ms = (time.time() - t0) * 1000.0
        finally:
            runner.close()

        cos = _cos(out, ref)
        maxabs = float((out.float() - ref.float()).abs().max())
        ref_scale = float(ref.abs().max())
        rel = maxabs / max(ref_scale, 1e-6)
        # 绝对容差 + 相对容差取其一：随机权重下 ResNet 的 logits 量级可能到 1e2，
        # 只看绝对值会误判，所以再给一个「相对 ref 峰值」的口径。
        ok = not fb_targets and cos >= 0.9999 and (maxabs <= tol or rel <= tol)
        rows.append({
            "name": name,
            "nodes": total_nodes,
            "npu_nodes": total_nodes - len(plan.fallback_nodes),
            "fallback": len(plan.fallback_nodes),
            "fallback_targets": fb_targets,
            "segments": len(plan.segments),
            "partition_ms": round(part_ms, 1),
            "compile_run_ms": round(run_ms, 1),
            "cos": cos,
            "maxabs": maxabs,
            "ref_absmax": ref_scale,
            "rel": rel,
            "ok": ok,
        })
        print(
            f"[{'OK' if ok else 'NG'}] {name:22s} nodes={total_nodes:3d} "
            f"fallback={len(plan.fallback_nodes):2d} segs={len(plan.segments)} "
            f"cos={cos:.7f} maxabs={maxabs:.2e} compile+run={run_ms:.0f}ms"
            + (f" fb={fb_targets}" if fb_targets else "")
        )

    passed = sum(1 for r in rows if r["ok"])
    print(f"\nX17 REAL MODELS models={len(rows)} all_npu={passed} "
          f"coverage={100.0 * passed / max(1, len(rows)):.1f}%")
    if args.json:
        Path(args.json).write_text(
            json.dumps({"models": len(rows), "all_npu": passed, "rows": rows},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"JSON -> {args.json}")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())