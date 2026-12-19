"""X47：视觉骨干 / 深度 / 超分 / 视频编码器架构整模型扫描（12 架构）。

统一小配置、f16、weights normal_(0, 0.05)，seed=0，全部单段全 NPU：
- 分类 / 骨干：PPLCNet、PPLCNetV3（backbone）、HGNetV2（backbone）、
  Cvt、AIMv2 vision、DINOv3 ViT、DINOv3 ConvNeXt、Swin；
- 图像密集预测：DPT（depth estimation）、DepthAnything（DINOv2 + DPT neck/head）、
  Swin2SR（image super-resolution）；
- 视频：Timesformer（divided space-time attention）。

本轮补齐的 lowering（通用，按架构）：
- `ConvTranspose`：去掉 bias 第 3 输入（VCL 的 ConvolutionBackpropData 第 3 端口
  是整型 output_shape，f16 bias 会报 `output_shape element type should be integer`），
  bias 改走 Reshape[1,C,1,1] → Expand → Add；
- `max_pool2d` 的 `ceil_mode=True`：按目标 out_shape 反推尾部显式 Pad（-30000 充当
  -inf），再走普通 MaxPool（HGNetV2 stem kernel=2/stride=1/ceil_mode=True）；
- `tile` 复用 repeat 的 Tile lowering；`meshgrid` 吸收 + `getitem` lowering：
  DINOv3 ViT 的 2D RoPE 中心坐标（meshgrid.ij → 两个 builtin getitem）重写成
  Unsqueeze + Expand，多输出 meshgrid 节点被吸收不再单独编译。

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


class _OutWrap(torch.nn.Module):
    """统一整理各模型输出：优先 last_hidden_state / logits / predicted_depth /
    reconstruction / feature_maps[-1]；其余取 tuple 第一项。"""

    def __init__(self, m, key: str = "pixel_values"):
        super().__init__()
        self.m = m
        self.key = key
        self.eval()

    def forward(self, x):
        out = self.m(**{self.key: x})
        for attr in ("last_hidden_state", "logits", "predicted_depth", "reconstruction"):
            if hasattr(out, attr):
                val = getattr(out, attr)
                if val is not None:
                    return val
        if hasattr(out, "feature_maps") and out.feature_maps is not None:
            return out.feature_maps[-1]
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        return out[0] if isinstance(out, (tuple, list)) else out


def build_cases():
    def dpt():
        from transformers import DPTConfig, DPTForDepthEstimation
        cfg = DPTConfig(
            hidden_size=32, num_hidden_layers=4, num_attention_heads=2,
            intermediate_size=64, image_size=32, patch_size=8,
            num_channels=3, readout_type="project", fusion_hidden_size=32,
            use_auxiliary_head=False, neck_hidden_sizes=(32, 32, 32, 32),
            backbone_out_indices=(0, 1, 2, 3),
        )
        m = DPTForDepthEstimation(cfg)
        _init(m)
        with torch.no_grad():
            # depth head 两层 ReLU 在 normal_(0, 0.05) 下输出全 0（数值对拍退化），
            # 把末层 conv bias 抬到 1.0 让深度图非平凡。
            m.head.head[-2].bias.fill_(1.0)
        return _OutWrap(m), (torch.randn(1, 3, 32, 32),)

    def depth_anything():
        from transformers import (
            DepthAnythingConfig, DepthAnythingForDepthEstimation,
        )
        cfg = DepthAnythingConfig(
            patch_size=8, reassemble_hidden_size=32,
            reassemble_factors=[4, 2, 1, 0.5], neck_hidden_sizes=[32, 32, 32, 32],
            fusion_hidden_size=32, head_in_index=-1, head_hidden_size=16,
            depth_estimation_type="relative", max_depth=1,
            backbone_config=dict(
                model_type="dinov2", hidden_size=32, num_hidden_layers=4,
                num_attention_heads=2, intermediate_size=64, image_size=32,
                patch_size=8, num_channels=3, hidden_act="gelu",
                reshape_hidden_states=False, out_indices=[1, 2, 3, 4],
            ),
        )
        m = DepthAnythingForDepthEstimation(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 32, 32),)

    def swin():
        from transformers import SwinConfig, SwinModel
        cfg = SwinConfig(
            image_size=32, patch_size=2, num_channels=3, embed_dim=16,
            depths=[1, 1, 1, 1], num_heads=[1, 1, 1, 1], window_size=2,
            mlp_ratio=2.0, drop_path_rate=0.0, hidden_act="gelu",
        )
        m = SwinModel(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 32, 32),)

    def swin2sr():
        from transformers import Swin2SRConfig, Swin2SRForImageSuperResolution
        cfg = Swin2SRConfig(
            image_size=16, patch_size=1, num_channels=3, embed_dim=16,
            depths=[1, 1], num_heads=[2, 2], window_size=4, mlp_ratio=2.0,
            upscale=2,
        )
        m = Swin2SRForImageSuperResolution(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 16, 16),)

    def timesformer():
        from transformers import TimesformerConfig, TimesformerModel
        cfg = TimesformerConfig(
            image_size=16, patch_size=8, num_channels=3, num_frames=4,
            hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=64,
        )
        m = TimesformerModel(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 4, 3, 16, 16),)

    def cvt():
        from transformers import CvtConfig, CvtModel
        cfg = CvtConfig(
            image_size=32, patch_size=8, num_channels=3,
            num_heads=[1, 2, 2], depths=[1, 1, 1], embed_dim=[32, 64, 128],
            mlp_ratios=[2.0, 2.0, 2.0], hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0, drop_path_rate=[0.0, 0.0, 0.0],
            attention_drop_rate=[0.0, 0.0, 0.0], drop_rate=[0.0, 0.0, 0.0],
        )
        m = CvtModel(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 32, 32),)

    def pplcnet():
        from transformers import PPLCNetConfig, PPLCNetForImageClassification
        cfg = PPLCNetConfig(
            scale=1.0, stem_channels=16, stem_stride=2, reduction=4,
            class_expand=32, depths=[1, 2, 2, 2, 2],
        )
        m = PPLCNetForImageClassification(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 64, 64),)

    def pplcnetv3():
        from transformers import PPLCNetV3Config, PPLCNetV3Backbone
        cfg = PPLCNetV3Config(
            scale=1.0, stem_channels=16, stem_stride=2, reduction=4,
            conv_symmetric_num=4, depths=[1, 2, 2, 2, 2],
        )
        m = PPLCNetV3Backbone(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 64, 64),)

    def hgnetv2():
        from transformers import HGNetV2Config, HGNetV2Backbone
        cfg = HGNetV2Config(
            num_channels=3, embedding_size=16, depths=[1, 1, 1, 1],
            hidden_sizes=[16, 32, 64, 128], hidden_act="relu",
        )
        m = HGNetV2Backbone(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 64, 64),)

    def aimv2_vision():
        from transformers import Aimv2VisionConfig, Aimv2VisionModel
        cfg = Aimv2VisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_channels=3, image_size=32,
            patch_size=8, hidden_act="silu",
        )
        m = Aimv2VisionModel(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 32, 32),)

    def dinov3_vit():
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        cfg = DINOv3ViTConfig(
            patch_size=8, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=2, hidden_act="gelu",
            image_size=32, num_channels=3,
        )
        m = DINOv3ViTModel(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 32, 32),)

    def dinov3_convnext():
        from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel
        cfg = DINOv3ConvNextConfig(
            num_channels=3, hidden_sizes=[16, 32, 64, 128],
            depths=[1, 1, 1, 1], hidden_act="gelu", image_size=32,
        )
        m = DINOv3ConvNextModel(cfg)
        _init(m)
        return _OutWrap(m), (torch.randn(1, 3, 32, 32),)

    return [
        ("dpt", dpt),
        ("depth_anything", depth_anything),
        ("swin", swin),
        ("swin2sr", swin2sr),
        ("timesformer", timesformer),
        ("cvt", cvt),
        ("pplcnet", pplcnet),
        ("pplcnetv3", pplcnetv3),
        ("hgnetv2", hgnetv2),
        ("aimv2_vision", aimv2_vision),
        ("dinov3_vit", dinov3_vit),
        ("dinov3_convnext", dinov3_convnext),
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
    print(f"\nX47 vision foundation sweep cases={len(rows)} all_npu={passed} "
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