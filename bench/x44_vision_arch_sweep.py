"""X44：transformers 5.5.4 视觉架构 + xLSTM 整模型扫描（14 架构）。

统一小配置、f16、weights normal_(0, 0.05)，全部**零前端修改、零新增 lowering**
直接通过（注册表保持 378 键）：
- 文本 / 循环：xLSTM（`qk_dim_factor=1.0, v_dim_factor=1.0`）
- 视觉 Transformer / CNN：DeiT、BEiT（`use_absolute_position_embeddings=False`）、
  ConvNextV2、SegFormer、PoolFormer、DINOv2、SwinV2、PVT、GLPN、FocalNet、
  MobileViT、LeViT、PVTv2。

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


class _TextWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids):
        out = self.m(input_ids=ids)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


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
    def text_xlstm():
        import transformers.models.xlstm as xm

        cfg = xm.xLSTMConfig(
            vocab_size=128, hidden_size=64, embedding_dim=64,
            num_hidden_layers=2, num_blocks=2, num_heads=4, chunk_size=8,
            autocast_kernel_dtype="float32", qk_dim_factor=1.0, v_dim_factor=1.0,
        )
        m = xm.xLSTMModel(cfg)
        _init(m)
        return _TextWrap(m).eval(), (torch.randint(3, 32, (1, 8)),)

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
    return [
        ("xlstm", text_xlstm),
        ("deit", vis("deit", "DeiTConfig", "DeiTModel", dict(vit_kw))),
        ("beit", vis("beit", "BeitConfig", "BeitModel", dict(
            vit_kw, vocab_size=128, use_absolute_position_embeddings=False))),
        ("convnextv2", vis("convnextv2", "ConvNextV2Config", "ConvNextV2Model", dict(
            num_channels=3, patch_size=4, num_stages=2,
            hidden_sizes=[32, 64], depths=[2, 2]))),
        ("segformer", vis("segformer", "SegformerConfig", "SegformerModel", dict(
            num_channels=3, num_encoder_blocks=2, depths=[2, 2], sr_ratios=[1, 1],
            hidden_sizes=[32, 64], patch_sizes=[3, 3], strides=[1, 2],
            num_attention_heads=[2, 4], mlp_ratios=[2, 2]))),
        ("poolformer", vis("poolformer", "PoolFormerConfig", "PoolFormerModel", dict(
            num_channels=3, num_encoder_blocks=2, depths=[2, 2],
            hidden_sizes=[32, 64], patch_sizes=[4, 4], strides=[2, 2],
            pool_size=3, mlp_ratio=2.0))),
        ("dinov2", vis("dinov2", "Dinov2Config", "Dinov2Model", dict(
            vit_kw, mlp_ratio=2, layerscale_value=1.0, drop_path_rate=0.0,
            use_swiglu_ffn=False))),
        ("swinv2", vis("swinv2", "Swinv2Config", "Swinv2Model", dict(
            image_size=32, patch_size=4, num_channels=3, embed_dim=32,
            depths=[2, 2], num_heads=[2, 4], window_size=8, mlp_ratio=2.0))),
        ("pvt", vis("pvt", "PvtConfig", "PvtModel", dict(
            image_size=32, num_channels=3, num_encoder_blocks=2, depths=[2, 2],
            sequence_reduction_ratios=[1, 1], hidden_sizes=[32, 64],
            patch_sizes=[4, 2], strides=[4, 2], num_attention_heads=[2, 4],
            mlp_ratios=[2, 2]))),
        ("glpn", vis("glpn", "GLPNConfig", "GLPNModel", dict(
            num_channels=3, num_encoder_blocks=2, depths=[2, 2],
            hidden_sizes=[32, 64], num_attention_heads=[2, 4],
            patch_sizes=[7, 3], strides=[4, 2], mlp_ratios=[2, 2],
            sr_ratios=[1, 1], drop_path_rate=0.0))),
        ("focalnet", vis("focalnet", "FocalNetConfig", "FocalNetModel", dict(
            image_size=32, patch_size=4, num_channels=3, embed_dim=32,
            hidden_sizes=[32, 64], depths=[2, 2], mlp_ratio=2.0, drop_path_rate=0.0))),
        ("mobilevit", vis("mobilevit", "MobileViTConfig", "MobileViTModel", dict(
            image_size=32, patch_size=2, num_channels=3, hidden_sizes=[16, 24, 32],
            num_attention_heads=2, mlp_ratio=2.0, expand_ratio=2.0, qkv_bias=True))),
        ("levit", vis("levit", "LevitConfig", "LevitModel", dict(
            image_size=32, num_channels=3, hidden_sizes=[32, 64], depths=[2, 2],
            num_attention_heads=[2, 4], key_dim=[16, 16], mlp_ratio=[2, 2],
            down_ops=[["Subsample", 64, 32, 4, 2, 2]]))),
        ("pvt_v2", vis("pvt_v2", "PvtV2Config", "PvtV2Model", dict(
            image_size=[32, 32], num_channels=3, num_encoder_blocks=2,
            depths=[2, 2], sr_ratios=[1, 1], hidden_sizes=[32, 64],
            patch_sizes=[7, 3], strides=[4, 2], num_attention_heads=[2, 4],
            mlp_ratios=[2, 2], qkv_bias=True, drop_path_rate=0.0))),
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
    print(f"\nX44 vision arch sweep cases={len(rows)} all_npu={passed} "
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