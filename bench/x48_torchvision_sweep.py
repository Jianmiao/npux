"""X48：torchvision 经典 / 现代视觉架构整模型扫描（21 架构）。

覆盖分类骨干、Transformer / 混合视觉骨干与稠密分割网络，统一小输入、f16、
随机初始化（norm 权重 ~1，conv/linear 权重 normal_(0, 0.05)），seed=0，全部单段全 NPU：
- 经典 CNN：AlexNet、VGG11-BN、DenseNet121、SqueezeNet1.0、ShuffleNetV2-x0.5、
  MNASNet0.5、GoogLeNet、Inception-v3；
- 现代 CNN / 混合：EfficientNet-B0、EfficientNet-V2-S、RegNetY-400MF、
  ResNeXt50-32x4d、WideResNet50-2、ConvNeXt-Tiny；
- 视觉 Transformer：ViT-B/16（小配置）、Swin-T、Swin-V2-T、MaxViT-T（小配置）；
- 稠密分割：LRASPP-MobileNetV3-Large、DeepLabV3-MobileNetV3-Large、FCN-ResNet50。

本轮补齐的 lowering（通用，按算子）：
- `unflatten.int` / `unflatten.default`：torchvision ViT 的 patch embedding
  `linear.unflatten(-1, [3, 32])`，按输出 shape 直接 Reshape；
- `swapaxes.default` / `swapaxes.int`：MaxViT 的窗口转置，复用 transpose lowering；
- `adaptive_avg_pool2d` 输出大于输入（AlexNet/VGG 小输入下的 6×6 / 7×7
  上采样分箱）：移除拒绝分支，直接走逐箱 Slice + ReduceMean 的精确 floor/ceil
  分箱路径（同一输入像素可被多个输出箱重复采样，与 torch 等价）；
- 活视图原地写功能化（Swin V2 的 `clone(qkv_bias) → slice → zero_`）：`zero_`
  没有 FX 数据流消费者，原死代码清理会把它删掉、把未清零 key bias 送进 linear
  （随机 bias 下数值误差 rel 1.6%）；`_has_live_view_inplace_copy` 扩展到 `zero_`
  触发 `run_decompositions` 转成 `slice_scatter + zero`，并新增 `zero.default`
  lowering（等价全零 Expand）。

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


def _randomize(module, scale: float = 0.05) -> None:
    """让未训练 torchvision 模型输出落在正常动态范围（BN/norm 权重 ~1）。"""
    norm_ids: set[int] = set()
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.running_mean.normal_(0.0, 0.1)
                m.running_var.fill_(1.0)
                if m.weight is not None:
                    m.weight.fill_(1.0)
                if m.bias is not None:
                    m.bias.zero_()
            elif isinstance(m, (torch.nn.LayerNorm, torch.nn.GroupNorm)):
                if m.weight is not None:
                    m.weight.fill_(1.0)
                if m.bias is not None:
                    m.bias.zero_()
            else:
                continue
            norm_ids.update(id(p) for p in m.parameters(recurse=False))
        for p in module.parameters():
            if p.dtype.is_floating_point and id(p) not in norm_ids:
                p.normal_(0.0, scale)


class _OutWrap(torch.nn.Module):
    """统一整理输出：分类模型取 logits，分割模型取 ``out``。"""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.eval()

    def forward(self, x):
        out = self.m(x)
        if isinstance(out, dict):
            return out["out"] if "out" in out else next(iter(out.values()))
        if isinstance(out, (tuple, list)):
            out = out[0]
        if hasattr(out, "logits"):
            out = out.logits
        return out


def build_cases():
    import torchvision
    from torchvision.models import segmentation as seg
    from torchvision.models.swin_transformer import (
        PatchMergingV2, SwinTransformer, SwinTransformerBlockV2,
    )
    from torchvision.models.vision_transformer import VisionTransformer
    from torchvision.models.maxvit import MaxVit

    T = torchvision.models

    def cls(fn, shape=(1, 3, 64, 64), **kwargs):
        def _make():
            m = _OutWrap(fn(weights=None, **kwargs).eval())
            _randomize(m)
            return m, (torch.randn(*shape),)
        return _make

    def seg_model(fn, shape=(1, 3, 64, 64)):
        def _make():
            m = _OutWrap(fn(weights=None, weights_backbone=None).eval())
            _randomize(m)
            return m, (torch.randn(*shape),)
        return _make

    def vit_small():
        m = VisionTransformer(
            image_size=32, patch_size=8, num_layers=2, num_heads=2,
            hidden_dim=32, mlp_dim=64, num_classes=10,
        )
        m.eval()
        m = _OutWrap(m)
        _randomize(m)
        return m, (torch.randn(1, 3, 32, 32),)

    def swin_small(v2: bool):
        def _make():
            kw = {}
            if v2:
                kw = {"block": SwinTransformerBlockV2,
                      "downsample_layer": PatchMergingV2}
            m = SwinTransformer(
                patch_size=[4, 4], embed_dim=16, depths=[1, 1, 1, 1],
                num_heads=[1, 1, 1, 1], window_size=[4, 4],
                num_classes=10, **kw,
            )
            m.eval()
            m = _OutWrap(m)
            _randomize(m)
            return m, (torch.randn(1, 3, 32, 32),)
        return _make

    def maxvit_small():
        m = MaxVit(
            input_size=(32, 32), stem_channels=16, partition_size=4,
            block_channels=[16, 32], block_layers=[1, 1], head_dim=16,
            stochastic_depth_prob=0.0, num_classes=10,
        )
        m.eval()
        m = _OutWrap(m)
        _randomize(m)
        return m, (torch.randn(1, 3, 32, 32),)

    return [
        ("alexnet", cls(T.alexnet)),
        ("vgg11_bn", cls(T.vgg11_bn)),
        ("densenet121", cls(T.densenet121)),
        ("squeezenet1_0", cls(T.squeezenet1_0)),
        ("shufflenet_v2_x0_5", cls(T.shufflenet_v2_x0_5)),
        ("mnasnet0_5", cls(T.mnasnet0_5)),
        ("efficientnet_b0", cls(T.efficientnet_b0)),
        ("efficientnet_v2_s", cls(T.efficientnet_v2_s)),
        ("regnet_y_400mf", cls(T.regnet_y_400mf)),
        ("resnext50_32x4d", cls(T.resnext50_32x4d)),
        ("wide_resnet50_2", cls(T.wide_resnet50_2)),
        ("convnext_tiny", cls(T.convnext_tiny)),
        ("googlenet", cls(T.googlenet, aux_logits=False)),
        ("inception_v3", cls(T.inception_v3, shape=(1, 3, 96, 96),
                             aux_logits=False, init_weights=False)),
        ("swin_t", swin_small(False)),
        ("swin_v2_t", swin_small(True)),
        ("vit_b_16", vit_small),
        ("maxvit_t", maxvit_small),
        ("lraspp_mobilenet_v3_large", seg_model(seg.lraspp_mobilenet_v3_large)),
        ("deeplabv3_mobilenet_v3_large",
         seg_model(seg.deeplabv3_mobilenet_v3_large)),
        ("fcn_resnet50", seg_model(seg.fcn_resnet50)),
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
                module, call_args, backend=backend, dtype="float16",
                fallback_device="cpu",
            )
        except Exception as exc:
            rows.append({
                "name": name, "stage": "export", "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc().splitlines()[-6:],
            })
            print(f"[NG] {name:30s} export 失败: {type(exc).__name__}: {exc}",
                  flush=True)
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
            print(f"[NG] {name:30s} 运行失败: {type(exc).__name__}: {exc}",
                  flush=True)
            continue
        finally:
            try:
                runner.close()
            except Exception:
                pass

        cos = _cos(out, ref)
        maxabs = float((out.float() - ref.float()).abs().max())
        rel = maxabs / max(float(ref.abs().max()), 1e-6)
        ok = (not fb and not errs and len(segs) == 1 and cos >= 0.9999
              and (maxabs <= 1e-2 or rel <= 1e-2))
        rows.append({
            "name": name, "stage": "run", "ok": ok,
            "fallback": len(fb), "fallback_nodes": fb,
            "segments": segs, "graph_ops": graph_ops, "ir_types": ir_types,
            "compile_errors": {str(k): v.splitlines()[0] for k, v in errs.items()},
            "cos": cos, "maxabs": maxabs, "rel": rel,
            "compile_run_ms": round(run_ms, 1),
        })
        print(
            f"[{'OK' if ok else 'NG'}] {name:30s} fallback={len(fb):3d} "
            f"segs={len(segs)} nodes={sum(n for _, n in segs):4d} "
            f"graph_ops={graph_ops} cos={cos:.7f} maxabs={maxabs:.2e} "
            f"rel={rel:.3e} {run_ms:.0f}ms"
            + (f" errs={list(errs)[:1]}" if errs else ""),
            flush=True,
        )

    passed = sum(1 for r in rows if r.get("ok"))
    print(f"\nX48 torchvision sweep cases={len(rows)} all_npu={passed} "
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