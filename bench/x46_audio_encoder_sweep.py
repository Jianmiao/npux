"""X46：音频 / 语音编码器架构整模型扫描（12 架构）。

统一小配置、f16、weights normal_(0, 0.05)，seed=0，全部单段全 NPU：
- wav2vec2 / hubert / wavlm / sew / sew_d / unispeech / unispeech_sat /
  wav2vec2_conformer（输入波形 1x4000）；
- wav2vec2_bert（输入声学特征 1x32x80，含 conformer 深度卷积 + 相对位置）；
- audio_spectrogram_transformer / whisper_encoder / speech_to_text_encoder
  （输入 log-mel 或声学特征）。

本轮补齐的 lowering（通用，按架构）：
- `_weight_norm` 静态折叠（weight_g/weight_v → 固定权重）+ 任意核大小均匀分组 conv1d；
- `avg_pool1d`、`glu`、`view_as`；
- `linear` 的非 lifted 动态 bias（打包参数 cat→chunk→getitem 后经 Gemm+Expand+Add）；
- `masked_fill` 的标量 lifted 常量 value；
- `to.device` 同整数 dtype 保持 i32 端口；unary 透传上游浮点掩码/位置链。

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


class _LastHiddenWrap(torch.nn.Module):
    """统一返回 last_hidden_state；输入特征按关键字区分。"""

    def __init__(self, m, key: str = "input_values"):
        super().__init__()
        self.m = m
        self.key = key

    def forward(self, x):
        out = self.m(**{self.key: x})
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        return out[0]


def build_cases():
    wave_kw = dict(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=128, conv_dim=(32, 32), conv_stride=(10, 5),
        conv_kernel=(20, 10), num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2, hidden_dropout=0.0,
        activation_dropout=0.0, attention_dropout=0.0, final_dropout=0.0,
        layerdrop=0.0,
    )

    def wave(module_name, cfg_name, model_name, extra=None):
        kw = dict(wave_kw)
        if extra:
            kw.update(extra)

        def make():
            import importlib

            mod = importlib.import_module(f"transformers.models.{module_name}")
            m = getattr(mod, model_name)(getattr(mod, cfg_name)(**kw))
            _init(m)
            return _LastHiddenWrap(m).eval(), (torch.randn(1, 4000),)

        return make

    def ast_make():
        from transformers.models.audio_spectrogram_transformer import ASTConfig, ASTModel
        cfg = ASTConfig(
            hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=128, num_mel_bins=64, max_length=64,
            patch_size=8, frequency_stride=8, time_stride=8,
            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        )
        m = ASTModel(cfg)
        _init(m)
        return _LastHiddenWrap(m).eval(), (torch.randn(1, 64, 64),)

    def whisper_make():
        from transformers.models.whisper import WhisperConfig, WhisperModel
        cfg = WhisperConfig(
            vocab_size=128, num_mel_bins=80, encoder_layers=2,
            encoder_attention_heads=4, decoder_layers=1,
            decoder_attention_heads=4, decoder_ffn_dim=128,
            encoder_ffn_dim=128, d_model=64, max_source_positions=64,
            max_target_positions=32, use_cache=False, dropout=0.0,
            attention_dropout=0.0, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, decoder_start_token_id=1,
        )
        enc = WhisperModel(cfg).get_encoder()
        _init(enc)
        return _LastHiddenWrap(enc, key="input_features").eval(), (torch.randn(1, 80, 128),)

    def s2t_make():
        from transformers.models.speech_to_text import Speech2TextConfig, Speech2TextModel
        cfg = Speech2TextConfig(
            vocab_size=128, encoder_layers=2, encoder_ffn_dim=128,
            encoder_attention_heads=4, decoder_layers=1,
            decoder_attention_heads=4, decoder_ffn_dim=128, d_model=64,
            num_conv_layers=2, conv_kernel_sizes=(5, 5), conv_channels=32,
            input_feat_per_channel=80, input_channels=1,
            max_source_positions=64, max_target_positions=32,
            use_cache=False, dropout=0.0, attention_dropout=0.0,
            activation_dropout=0.0, pad_token_id=1, bos_token_id=0,
            eos_token_id=2, decoder_start_token_id=2,
        )
        enc = Speech2TextModel(cfg).get_encoder()
        _init(enc)
        return _LastHiddenWrap(enc, key="input_features").eval(), (torch.randn(1, 64, 80),)

    def w2vbert_make():
        from transformers.models.wav2vec2_bert import Wav2Vec2BertConfig, Wav2Vec2BertModel
        cfg = Wav2Vec2BertConfig(
            hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=128, feature_projection_input_dim=80,
            apply_spec_augment=False, layerdrop=0.0,
            conv_depthwise_kernel_size=7, position_embeddings_type="relative_key",
            conformer_conv_dropout=0.0, hidden_dropout=0.0,
            attention_dropout=0.0, activation_dropout=0.0,
            final_dropout=0.0, feat_proj_dropout=0.0,
        )
        m = Wav2Vec2BertModel(cfg)
        _init(m)
        return (_LastHiddenWrap(m, key="input_features").eval(),
                (torch.randn(1, 32, 80),))

    return [
        ("wav2vec2", wave("wav2vec2", "Wav2Vec2Config", "Wav2Vec2Model")),
        ("hubert", wave("hubert", "HubertConfig", "HubertModel")),
        ("wavlm", wave("wavlm", "WavLMConfig", "WavLMModel")),
        ("sew", wave("sew", "SEWConfig", "SEWModel")),
        ("sew_d", wave("sew_d", "SEWDConfig", "SEWDModel", dict(activation_function="gelu"))),
        ("unispeech", wave("unispeech", "UniSpeechConfig", "UniSpeechModel")),
        ("unispeech_sat", wave("unispeech_sat", "UniSpeechSatConfig", "UniSpeechSatModel")),
        ("wav2vec2_conformer",
         wave("wav2vec2_conformer", "Wav2Vec2ConformerConfig", "Wav2Vec2ConformerModel")),
        ("wav2vec2_bert", w2vbert_make),
        ("ast", ast_make),
        ("whisper_encoder", whisper_make),
        ("speech_to_text_encoder", s2t_make),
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
    print(f"\nX46 audio encoder sweep cases={len(rows)} all_npu={passed} "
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