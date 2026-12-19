"""X49：OCR / 文档视觉架构整模型扫描（9 架构）。

覆盖 OCR 识别、文档矫正、版面/文档理解与 OCR 视觉编码器，统一小输入、f16、
随机初始化、seed=0，全部单段全 NPU：
- OCR 识别：PP-OCRv5 Mobile Rec（PPLCNetV3 + SVTR）、PP-OCRv5 Server Rec
  （HGNetV2 + SVTR）；
- 文档矫正：UVDoc（ResNet 编码器 + 多尺度 bridge + 2D 坐标输出）；
- 文档理解 / OCR 视觉塔：DonutSwin、Pix2Struct Vision、GOT-OCR2 Vision、
  Florence-2 Vision、GLM-OCR Vision、LightOnOCR（Pixtral Vision）。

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
    """让未训练模型的输出落在正常动态范围（norm/BN 权重 ~1）。"""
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
            elif isinstance(m, (torch.nn.LayerNorm, torch.nn.GroupNorm, torch.nn.BatchNorm2d)):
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
    """统一整理输出：优先 last_hidden_state，再 logits / dict / 首个张量。"""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.eval()

    def forward(self, *args):
        out = self.m(*args)
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            return out.last_hidden_state
        if hasattr(out, "logits") and out.logits is not None:
            return out.logits
        if isinstance(out, dict):
            return next(iter(out.values()))
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


class _GlmOcrStaticWrap(torch.nn.Module):
    """GLM-OCR 视觉塔的静态单图包装。

    原模型 forward 用 grid_thw 张量做 Python 循环 / lengths.tolist()，
    torch.export 会因数据依赖的符号形状报 GuardOnDataDependentSymNode；
    单图 grid=(1,4,4) 时等价于把 grid 值写成 Python 常量，并把“按长度 split
    后逐块 attention”简化为整段单序列 attention（split 结果只有 1 块）。
    """

    def __init__(self, m, t: int = 1, h: int = 4, w: int = 4):
        super().__init__()
        self.m = m
        self.t, self.h, self.w = int(t), int(h), int(w)

    @staticmethod
    def _attn(attn, hidden_states, position_embeddings):
        import transformers.models.glm_ocr.modeling_glm_ocr as gm
        seq_length = hidden_states.shape[0]
        q, k, v = (
            attn.qkv(hidden_states)
            .reshape(seq_length, 3, attn.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        q = attn.q_norm(q)
        k = attn.k_norm(k)
        cos, sin = position_embeddings
        q, k = gm.apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        interface = gm.ALL_ATTENTION_FUNCTIONS.get_interface(
            attn.config._attn_implementation, gm.eager_attention_forward)
        out, _ = interface(
            attn, q, k, v, attention_mask=None,
            scaling=attn.scaling, dropout=0.0, is_causal=False)
        return attn.proj(out.reshape(seq_length, -1).contiguous())

    def forward(self, hidden_states):
        m = self.m
        t, h, w = self.t, self.h, self.w
        merge = m.spatial_merge_size
        hidden_states = m.patch_embed(hidden_states)
        hpos = torch.arange(h).unsqueeze(1).expand(-1, w)
        hpos = hpos.reshape(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).flatten()
        wpos = torch.arange(w).unsqueeze(0).expand(h, -1)
        wpos = wpos.reshape(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).flatten()
        pos_ids = torch.stack([hpos, wpos], dim=-1).repeat(t, 1)
        full = m.rotary_pos_emb(max(h, w))
        rot = full[pos_ids].flatten(1)
        emb = torch.cat((rot, rot), dim=-1)
        pos_emb = (emb.cos(), emb.sin())
        for blk in m.blocks:
            hidden_states = hidden_states + self._attn(
                blk.attn, blk.norm1(hidden_states), pos_emb)
            hidden_states = hidden_states + blk.mlp(blk.norm2(hidden_states))
        hidden_states = m.post_layernorm(hidden_states)
        hidden_states = hidden_states.view(
            -1, merge, merge, hidden_states.shape[-1]).permute(0, 3, 1, 2)
        return m.downsample(hidden_states).view(-1, m.config.out_hidden_size)


def build_cases():
    from transformers import (
        DonutSwinConfig, DonutSwinModel,
        Florence2VisionConfig,
        GlmOcrVisionConfig, GlmOcrVisionModel,
        GotOcr2VisionConfig,
        HGNetV2Config,
        LightOnOcrConfig,
        Pix2StructVisionConfig, Pix2StructVisionModel,
        PixtralVisionModel,
        PPLCNetV3Config,
        PPOCRV5MobileRecConfig, PPOCRV5MobileRecForTextRecognition,
        PPOCRV5ServerRecConfig, PPOCRV5ServerRecForTextRecognition,
        UVDocBackboneConfig, UVDocConfig, UVDocModel,
    )
    from transformers.models.florence2.modeling_florence2 import Florence2VisionBackbone
    from transformers.models.got_ocr2.modeling_got_ocr2 import GotOcr2VisionEncoder

    def _wrap(m, args):
        m.eval()
        m = _OutWrap(m)
        _randomize(m)
        return m, args

    def donut_swin():
        cfg = DonutSwinConfig(
            image_size=32, patch_size=4, num_channels=3, embed_dim=16,
            depths=[1, 1], num_heads=[1, 1], window_size=4, mlp_ratio=2.0,
            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
            drop_path_rate=0.0, use_absolute_embeddings=False,
        )
        return _wrap(DonutSwinModel(cfg), (torch.randn(1, 3, 32, 32),))

    def pix2struct_vision():
        cfg = Pix2StructVisionConfig(
            hidden_size=32, patch_embed_hidden_size=32, d_ff=64, d_kv=8,
            num_hidden_layers=2, num_attention_heads=2, seq_len=16,
            relative_attention_num_buckets=8, relative_attention_max_distance=8,
        )
        flat = torch.randn(1, 16, 2 + 32)
        rows = torch.arange(16).div(4, rounding_mode="floor").float()
        cols = torch.arange(16).remainder(4).float()
        flat[:, :, 0] = rows
        flat[:, :, 1] = cols
        return _wrap(Pix2StructVisionModel(cfg), (flat,))

    def pp_ocrv5_mobile_rec():
        back = PPLCNetV3Config(
            scale=0.5, stem_channels=16, stem_stride=2, reduction=4,
            conv_symmetric_num=4, depths=[1, 1, 1, 1, 1],
            out_features=["stage2", "stage3", "stage4", "stage5"],
            out_indices=[2, 3, 4, 5], divisor=16,
        )
        cfg = PPOCRV5MobileRecConfig(
            backbone_config=back, hidden_size=32, mlp_ratio=2.0, depth=1,
            head_out_channels=16, num_attention_heads=2,
        )
        return _wrap(
            PPOCRV5MobileRecForTextRecognition(cfg),
            (torch.randn(1, 3, 128, 192),),
        )

    def pp_ocrv5_server_rec():
        back = HGNetV2Config(
            num_channels=3, embedding_size=16, depths=[1, 1, 1, 1],
            hidden_sizes=[16, 32, 64, 128],
            stem_channels=(3, 8, 16),
            stage_in_channels=(16, 16, 32, 64),
            stage_mid_channels=(8, 16, 32, 64),
            stage_out_channels=(16, 32, 64, 128),
            stage_num_blocks=(1, 1, 1, 1),
            stage_downsample=(False, True, True, True),
            stage_downsample_strides=(2, 2, 2, 2),
            stage_light_block=(False, False, True, True),
            stage_kernel_size=(3, 3, 5, 5),
            stage_numb_of_layers=(1, 1, 1, 1),
            hidden_act="relu",
            out_features=["stage1", "stage2", "stage3", "stage4"],
        )
        cfg = PPOCRV5ServerRecConfig(
            backbone_config=back, hidden_size=32, mlp_ratio=2.0, depth=1,
            head_out_channels=16, num_attention_heads=2,
        )
        return _wrap(
            PPOCRV5ServerRecForTextRecognition(cfg),
            (torch.randn(1, 3, 128, 192),),
        )

    def uvdoc():
        bcfg = UVDocBackboneConfig(
            resnet_head=((3, 8), (8, 8)),
            resnet_configs=(
                ((8, 8, 1, False), (8, 8, 3, False)),
                ((8, 16, 1, True), (16, 16, 3, False)),
                ((16, 32, 1, True), (32, 32, 3, False)),
            ),
            stage_configs=(
                ((32, 1),), ((32, 2),), ((32, 5),),
                ((32, 8), (32, 3), (32, 2)),
                ((32, 12), (32, 7), (32, 4)),
                ((32, 18), (32, 12), (32, 6)),
            ),
            out_features=[
                "stage1", "stage2", "stage3", "stage4", "stage5", "stage6",
            ],
        )
        cfg = UVDocConfig(
            backbone_config=bcfg, bridge_connector=(32, 32),
            out_point_positions2D=((32, 16), (16, 2)),
        )
        return _wrap(UVDocModel(cfg), (torch.randn(1, 3, 64, 64),))

    def got_ocr2_vision():
        cfg = GotOcr2VisionConfig(
            hidden_size=32, output_channels=16, num_hidden_layers=2,
            num_attention_heads=2, image_size=32, patch_size=4,
            window_size=4, global_attn_indexes=[1], mlp_dim=64,
            use_abs_pos=True, use_rel_pos=True,
        )
        return _wrap(GotOcr2VisionEncoder(cfg), (torch.randn(1, 3, 32, 32),))

    def florence2_vision():
        cfg = Florence2VisionConfig(
            in_channels=3, depths=[1, 1, 1, 1], patch_size=[3, 3, 3, 3],
            patch_stride=[2, 2, 2, 2], patch_padding=[1, 1, 1, 1],
            patch_prenorm=[False, True, True, True],
            embed_dim=[8, 16, 32, 64], num_heads=[1, 1, 2, 2],
            num_groups=[2, 4, 8, 16], window_size=4, drop_path_rate=0.0,
            mlp_ratio=2.0, projection_dim=64,
        )
        return _wrap(Florence2VisionBackbone(cfg), (torch.randn(1, 3, 32, 32),))

    def glm_ocr_vision():
        cfg = GlmOcrVisionConfig(
            depth=1, hidden_size=32, hidden_act="silu", attention_bias=True,
            num_heads=2, in_channels=3, image_size=32, patch_size=4,
            spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=16,
            intermediate_size=64,
        )
        hs = torch.randn(1 * 4 * 4, 3 * 2 * 4 * 4)
        return _wrap(_GlmOcrStaticWrap(GlmOcrVisionModel(cfg), 1, 4, 4), (hs,))

    def lighton_ocr_vision():
        cfg = LightOnOcrConfig()
        cfg.vision_config.hidden_size = 32
        cfg.vision_config.intermediate_size = 64
        cfg.vision_config.num_hidden_layers = 2
        cfg.vision_config.num_attention_heads = 2
        cfg.vision_config.head_dim = 16
        cfg.vision_config.image_size = 32
        cfg.vision_config.patch_size = 8
        return _wrap(PixtralVisionModel(cfg.vision_config), (torch.randn(1, 3, 32, 32),))

    return [
        ("donut_swin", donut_swin),
        ("pix2struct_vision", pix2struct_vision),
        ("pp_ocrv5_mobile_rec", pp_ocrv5_mobile_rec),
        ("pp_ocrv5_server_rec", pp_ocrv5_server_rec),
        ("uvdoc", uvdoc),
        ("got_ocr2_vision", got_ocr2_vision),
        ("florence2_vision", florence2_vision),
        ("glm_ocr_vision", glm_ocr_vision),
        ("lighton_ocr_vision", lighton_ocr_vision),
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
    print(f"\nX49 OCR/document sweep cases={len(rows)} all_npu={passed} "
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