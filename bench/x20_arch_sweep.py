"""X20：第二轮跨架构扫（RoBERTa / T5 encoder / Whisper encoder / Swin / ConvNeXt / MobileNetV2）。

X19 覆盖了 BERT 系与 ViT/GPT-2。这一轮挑前端形态差得更远的六个：

- ``roberta``：与 BERT 同族但 ``type_vocab_size=1``、``padding_idx`` 不同；
- ``t5_encoder``：相对位置偏置（分桶 + embedding lookup），没有绝对位置嵌入；
- ``whisper_encoder``：前置 Conv1d + 正弦位置嵌入 + 全注意力；
- ``swin``：窗口注意力、``roll``、patch merging（窗口内 reshape/transpose 很多）；
- ``convnext``：``channels_last`` 的 LayerNorm（permute 往返）+ depthwise Conv2d；
- ``mobilenet_v2``：torchvision 真网（depthwise 分离卷积 + ReLU6 + 全局池化）。

用法：
    .\\.venv\\Scripts\\python.exe bench\\x20_arch_sweep.py --json docs\\x20_arch_sweep.json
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


def _fix_bn(module) -> None:
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.normal_(0.0, 0.5)
                m.running_var.uniform_(0.5, 1.5)
                m.weight.normal_(1.0, 0.05)
                m.bias.normal_(0.0, 0.05)


class _Wrap(torch.nn.Module):
    """只取 `last_hidden_state`：HF 的返回对象带 pooler/attentions，不能直接比。"""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, *a):
        return self.m(*a).last_hidden_state


class _Enc(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.e = encoder

    def forward(self, mel):
        return self.e(mel).last_hidden_state


def build_cases():
    def roberta():
        from transformers import RobertaConfig, RobertaModel

        cfg = RobertaConfig(
            vocab_size=128, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=128, max_position_embeddings=66, type_vocab_size=1,
        )
        m = RobertaModel(cfg)
        _init(m)
        return _Wrap(m).eval(), (torch.randint(0, 128, (2, 16)),)

    def t5_encoder():
        from transformers import T5Config, T5EncoderModel

        cfg = T5Config(
            vocab_size=128, d_model=64, d_ff=128, num_layers=2, num_heads=4, d_kv=16,
            relative_attention_num_buckets=8, dropout_rate=0.0,
        )
        m = T5EncoderModel(cfg)
        _init(m)
        return _Wrap(m).eval(), (torch.randint(0, 128, (2, 16)),)

    def whisper_encoder():
        from transformers import WhisperConfig, WhisperModel

        cfg = WhisperConfig(
            vocab_size=128, d_model=64, encoder_layers=2, decoder_layers=2,
            encoder_attention_heads=4, decoder_attention_heads=4,
            encoder_ffn_dim=128, decoder_ffn_dim=128,
            num_mel_bins=16, max_source_positions=8, pad_token_id=0,
        )
        m = WhisperModel(cfg)
        _init(m)
        # Whisper encoder 吃 [batch, num_mel_bins, frames]，frames 必须是 max_source_positions*4
        return _Enc(m.encoder).eval(), (torch.randn(1, 16, 16),)

    def swin():
        from transformers import SwinConfig, SwinModel

        cfg = SwinConfig(
            image_size=32, patch_size=4, num_channels=3, embed_dim=32,
            depths=[1, 2], num_heads=[2, 4], window_size=4, mlp_ratio=2,
        )
        m = SwinModel(cfg)
        _init(m)
        return _Wrap(m).eval(), (torch.randn(1, 3, 32, 32),)

    def convnext():
        from transformers import ConvNextConfig, ConvNextModel

        cfg = ConvNextConfig(
            num_channels=3, depths=[1, 1], hidden_sizes=[32, 64],
            image_size=32, num_stages=2,
        )
        m = ConvNextModel(cfg)
        _init(m)
        return _Wrap(m).eval(), (torch.randn(1, 3, 32, 32),)

    def mobilenet_v2():
        from torchvision.models import mobilenet_v2

        m = mobilenet_v2(num_classes=10)
        _init(m)
        _fix_bn(m)
        return m.eval(), (torch.randn(1, 3, 224, 224),)

    return [
        ("roberta", roberta),
        ("t5_encoder", t5_encoder),
        ("whisper_encoder", whisper_encoder),
        ("swin_tiny", swin),
        ("convnext_tiny", convnext),
        ("mobilenet_v2", mobilenet_v2),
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
    print(f"\nX20 ARCH SWEEP cases={len(rows)} all_npu={passed} "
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