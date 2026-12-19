"""X45：视觉骨干 / 多模态视觉塔第二轮整模型扫描（15 架构）。

统一小配置、f16、weights normal_(0, 0.05)，seed=0：
- **修复后可跑（1）**：SigLIP Vision——`aten_lowering.py` 的 `_lower_conv2d` 扩展支持
  `conv2d.padding` overload（`input, weight, bias, stride=[1,1], padding="valid",
  dilation=1, groups=1`，patch_embedding 用 stride=patch_size + padding="valid"），
  注册表 378→379 键；
- **原生直接通过（14）**：ConvNeXt / MobileNetV1 / MobileNetV2 / RegNet / ViT /
  ViT-MSN / SwiftFormer / CLIP Vision / Chinese-CLIP Vision / AltCLIP Vision /
  MetaClip-2 Vision / CLIPSeg Vision / OwlViT Vision / OwlV2 Vision。

断言口径同前：0 回退、单段全 NPU、compile_errors 为空、cos ≥ 0.9999、
maxabs ≤ 1e-2（或 rel ≤ 1e-2）。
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


class _ImageWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        out = self.m(pixel_values=pixel_values)
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        return out[0]


def build_cases():
    def vis(module_name, cfg_name, model_name, kw, image_size=32):
        def make():
            import importlib

            mod = importlib.import_module(f"transformers.models.{module_name}")
            m = getattr(mod, model_name)(getattr(mod, cfg_name)(**kw))
            _init(m)
            return _ImageWrap(m).eval(), (torch.randn(1, 3, image_size, image_size),)

        return make

    vit_kw = dict(
        image_size=32, patch_size=4, num_channels=3, hidden_size=64,
        num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
    )
    clip_kw = dict(vit_kw, hidden_act="quick_gelu")
    siglip_kw = dict(vit_kw, hidden_act="gelu_pytorch_tanh")
    return [
        ("convnext", vis("convnext", "ConvNextConfig", "ConvNextModel", dict(
            image_size=32, num_channels=3, patch_size=4, num_stages=2,
            hidden_sizes=[32, 64], depths=[2, 2]))),
        ("mobilenet_v1", vis("mobilenet_v1", "MobileNetV1Config", "MobileNetV1Model", dict(
            image_size=32, num_channels=3))),
        ("mobilenet_v2", vis("mobilenet_v2", "MobileNetV2Config", "MobileNetV2Model", dict(
            image_size=32, num_channels=3))),
        ("regnet", vis("regnet", "RegNetConfig", "RegNetModel", dict(
            num_channels=3, embedding_size=16, hidden_sizes=[32, 64, 64, 64],
            depths=[1, 1, 1, 1], group_width=8))),
        ("vit", vis("vit", "ViTConfig", "ViTModel", dict(vit_kw))),
        ("vit_msn", vis("vit_msn", "ViTMSNConfig", "ViTMSNModel", dict(vit_kw))),
        ("swiftformer", vis("swiftformer", "SwiftFormerConfig", "SwiftFormerModel", dict(
            image_size=32, num_channels=3, embed_dims=[16, 24, 32, 48], depths=[1, 1, 1, 1]))),
        ("siglip_vision", vis("siglip", "SiglipVisionConfig", "SiglipVisionModel", siglip_kw)),
        ("clip_vision", vis("clip", "CLIPVisionConfig", "CLIPVisionModel", clip_kw)),
        ("chinese_clip_vision", vis("chinese_clip", "ChineseCLIPVisionConfig",
                                     "ChineseCLIPVisionModel", clip_kw)),
        ("altclip_vision", vis("altclip", "AltCLIPVisionConfig", "AltCLIPVisionModel", clip_kw)),
        ("metaclip2_vision", vis("metaclip_2", "MetaClip2VisionConfig",
                                  "MetaClip2VisionModel", clip_kw)),
        ("clipseg_vision", vis("clipseg", "CLIPSegVisionConfig", "CLIPSegVisionModel", clip_kw)),
        ("owlvit_vision", vis("owlvit", "OwlViTVisionConfig", "OwlViTVisionModel", clip_kw)),
        ("owlv2_vision", vis("owlv2", "Owlv2VisionConfig", "Owlv2VisionModel", clip_kw)),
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
        except Exception as exc:
            rows.append({
                "name": name, "stage": "run", "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc().splitlines()[-6:],
            })
            print(f"[NG] {name:24s} 运行失败: {type(exc).__name__}: {exc}", flush=True)
            continue
        finally:
            try:
                runner.close()
            except Exception:
                pass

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
    print(f"\nX45 vision layer sweep cases={len(rows)} all_npu={passed} "
          f"coverage={100.0 * passed / max(1, len(rows)):.1f}%", flush=True)
    if args.json:
        Path(args.json).write_text(
            json.dumps({"total": len(rows), "passed": passed, "rows": rows},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())