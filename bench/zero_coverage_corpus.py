"""Z22：Z 零编译路径算子覆盖审计语料。

可复现的小配置模型语料，供 ``bench/zero_coverage_audit.py`` 使用：
- Tier 0：SDXL 风格 VAE ResBlock / Attention / CLIP 文本块 / UNet Conv 块回归锚点；
- Tier 1：Transformer decoder、文本/视觉编码器、经典 CNN、音频编码器；
- Tier 2：3D 卷积、RNN/GRU、MoE、SSM 与数据依赖动态输出边界样本。

所有 builder 在本机 lazy 构造模型，随机初始化统一 seed，输出统一整理成单个张量。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)


@dataclass
class CoverageCase:
    id: str
    tier: int
    family: str
    description: str
    builder: Callable[[], tuple[nn.Module, tuple]]


def _init(module: nn.Module, scale: float = 0.05) -> None:
    """让未训练小模型输出落在正常动态范围：norm 权重 1/bias 0，其余 normal(0, scale)。"""
    norm_ids: set[int] = set()
    with torch.no_grad():
        for m in module.modules():
            if isinstance(
                m,
                (
                    nn.BatchNorm1d,
                    nn.BatchNorm2d,
                    nn.BatchNorm3d,
                    nn.LayerNorm,
                    nn.GroupNorm,
                ),
            ):
                if getattr(m, "weight", None) is not None:
                    m.weight.fill_(1.0)
                if getattr(m, "bias", None) is not None:
                    m.bias.zero_()
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.running_mean.zero_()
                    m.running_var.fill_(1.0)
                norm_ids.update(id(p) for p in m.parameters(recurse=False))
        for p in module.parameters():
            if p.dtype.is_floating_point and id(p) not in norm_ids:
                p.normal_(0.0, scale)
    module.eval()


def _first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if hasattr(out, "logits"):
        return out.logits
    if hasattr(out, "out") and isinstance(out.out, torch.Tensor):
        return out.out
    if isinstance(out, (tuple, list)):
        for v in out:
            if isinstance(v, torch.Tensor):
                return v
        return _first_tensor(out[0])
    if isinstance(out, dict):
        for v in out.values():
            if isinstance(v, torch.Tensor):
                return v
    raise TypeError(f"无法从输出中提取张量: {type(out).__name__}")


class _TensorOut(nn.Module):
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, *args):
        return _first_tensor(self.m(*args))


class _IdsLastHidden(nn.Module):
    def __init__(self, m: nn.Module, use_cache: bool = False):
        super().__init__()
        self.m = m
        self.use_cache = use_cache

    def forward(self, ids):
        kw = {"input_ids": ids}
        if self.use_cache:
            kw["use_cache"] = False
        return _first_tensor(self.m(**kw).last_hidden_state)


# ---------------------------------------------------------------------------
# Tier 0：SDXL 风格回归锚点（小尺寸、非规则空间尺寸）
# ---------------------------------------------------------------------------


class _VaeResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.GroupNorm(4, 8)
        self.conv1 = nn.Conv2d(8, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)

    def forward(self, x):
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        h = F.silu(h)
        h = self.conv2(h)
        return x + h


class _VaeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.GroupNorm(4, 8)
        self.qkv = nn.Linear(8, 24)
        self.proj = nn.Linear(8, 8)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x).permute(0, 2, 3, 1).reshape(b, h * w, c)
        qkv = self.qkv(y)
        q, k, v = qkv.chunk(3, dim=-1)
        att = torch.softmax(q @ k.transpose(-1, -2) * (c ** -0.5), dim=-1)
        y = (att @ v + y).reshape(b, h, w, c).permute(0, 3, 1, 2)
        return x + self.proj(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _ClipTextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 96)
        self.norm = nn.LayerNorm(96)
        self.fc2 = nn.Linear(96, 96)
        self.out = nn.Linear(96, 32)

    def forward(self, x):
        h = F.gelu(self.fc1(x))
        h = self.norm(h)
        h = h + F.gelu(self.fc2(h))
        return self.out(h)


class _UnetConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 8, 3, stride=2, padding=1)
        self.norm = nn.GroupNorm(4, 8)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)

    def forward(self, x):
        h = F.silu(self.norm(self.conv1(x)))
        h = self.conv2(h)
        up = F.interpolate(h, scale_factor=2, mode="nearest")
        return up[:, :, : x.shape[-2], : x.shape[-1]]


class _Conv3dSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(2, 4, 3, padding=1)
        self.pool = nn.MaxPool3d(2)
        self.conv2 = nn.Conv3d(4, 6, 3, padding=1)

    def forward(self, x):
        h = self.pool(F.relu(self.conv1(x)))
        h = self.conv2(h)
        return h.mean(dim=(2, 3, 4))


class _LstmSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(16, 24, num_layers=1, batch_first=True)

    def forward(self, x):
        out, _ = self.rnn(x)
        return out


class _GruSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(16, 24, num_layers=1, batch_first=True)

    def forward(self, x):
        out, _ = self.rnn(x)
        return out


class _NonZeroDynamic(nn.Module):
    def forward(self, x):
        idx = torch.nonzero(x.abs() > 0.5, as_tuple=False)
        return x.reshape(-1)[idx[:, 1]] if idx.numel() else x.sum()


class _LeakyAlpha(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        return self.act(x)


class _EluAlpha(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = nn.ELU(alpha=0.5)

    def forward(self, x):
        return self.act(x)


class _ConvGroupsDilation(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 8, 3, padding=2, dilation=2, groups=2)

    def forward(self, x):
        return self.conv(x)


class _ConvTransposeEdge(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.ConvTranspose2d(4, 8, 3, stride=2, padding=1, output_padding=1)

    def forward(self, x):
        return self.conv(x)


class _PoolCeil(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2, stride=2, ceil_mode=True, padding=1)

    def forward(self, x):
        return self.pool(x)


class _PadReflect(nn.Module):
    def forward(self, x):
        return F.pad(x, (1, 2, 1, 2), mode="reflect")


class _UpsampleBilinear(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class _ReduceTuple(nn.Module):
    def forward(self, x):
        return x.sum(dim=(1, 2), keepdim=True)


class _LayerNormEps(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32, eps=1e-3)

    def forward(self, x):
        return self.norm(x)


class _SliceStep(nn.Module):
    def forward(self, x):
        return x[:, ::2, 1::3]


def _build_cases() -> list[CoverageCase]:
    def simple_builder(fn):
        def make():
            mod, args = fn()
            _init(mod)
            return mod, args

        return make

    # ---- Tier 0 ---------------------------------------------------------
    def t0_resblock():
        return _VaeResBlock(), (torch.randn(1, 8, 13, 17),)

    def t0_vae_attn():
        return _VaeAttention(), (torch.randn(1, 8, 13, 17),)

    def t0_clip_block():
        return _ClipTextBlock(), (torch.randn(2, 7, 32),)

    def t0_unet_block():
        return _UnetConvBlock(), (torch.randn(1, 4, 15, 19),)

    # ---- Tier 1: decoders ----------------------------------------------
    def llama_l1():
        from transformers import LlamaConfig, LlamaModel

        cfg = LlamaConfig(
            vocab_size=128, hidden_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=128,
            max_position_embeddings=64, rms_norm_eps=1e-6,
        )
        m = LlamaModel(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def qwen2_l1():
        from transformers import Qwen2Config, Qwen2Model

        cfg = Qwen2Config(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            use_sliding_window=False,
        )
        m = Qwen2Model(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def mistral_l1():
        from transformers import MistralConfig, MistralModel

        cfg = MistralConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=64,
        )
        m = MistralModel(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def gemma_l1():
        from transformers import GemmaConfig, GemmaModel

        cfg = GemmaConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=64,
        )
        m = GemmaModel(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def phi_l1():
        from transformers import PhiConfig, PhiModel

        cfg = PhiConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
            partial_rotary_factor=0.5,
        )
        m = PhiModel(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    # ---- Tier 1: text / vision encoders --------------------------------
    def bert_l1():
        from transformers import BertConfig, BertModel

        cfg = BertConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=64,
            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        )
        m = BertModel(cfg)
        _init(m)
        return _IdsLastHidden(m), (torch.randint(0, 128, (1, 8)),)

    def clip_text_l1():
        from transformers import CLIPTextConfig, CLIPTextModel

        cfg = CLIPTextConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=16, projection_dim=32,
            pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )
        m = CLIPTextModel(cfg)
        _init(m)
        return _IdsLastHidden(m), (torch.randint(0, 128, (1, 8)),)

    def bart_decoder_l1():
        from transformers import BartConfig
        from transformers.models.bart.modeling_bart import BartDecoder

        cfg = BartConfig(
            vocab_size=128, d_model=64, decoder_layers=1, decoder_attention_heads=4,
            decoder_ffn_dim=128, encoder_layers=1, encoder_attention_heads=4,
            encoder_ffn_dim=128, max_position_embeddings=64, decoder_start_token_id=0,
            pad_token_id=0, eos_token_id=1,
        )
        dec = BartDecoder(cfg)

        class _BW(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.d = d

            def forward(self, ids, enc, enc_mask):
                return self.d(
                    input_ids=ids, encoder_hidden_states=enc,
                    encoder_attention_mask=enc_mask, use_cache=False,
                ).last_hidden_state

        _init(dec)
        return _BW(dec), (
            torch.randint(0, 128, (1, 8)),
            torch.randn(1, 6, 64),
            torch.ones(1, 6, dtype=torch.long),
        )

    def vit_small():
        from torchvision.models.vision_transformer import VisionTransformer

        m = VisionTransformer(
            image_size=32, patch_size=8, num_layers=2, num_heads=2,
            hidden_dim=32, mlp_dim=64, num_classes=10,
        )
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def swin_small():
        from torchvision.models.swin_transformer import SwinTransformer

        m = SwinTransformer(
            patch_size=[4, 4], embed_dim=16, depths=[1, 1, 1, 1],
            num_heads=[1, 1, 1, 1], window_size=[4, 4], num_classes=10,
        )
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def resnet18_small():
        import torchvision

        m = torchvision.models.resnet18(weights=None, num_classes=10)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def mobilenet_v3_small():
        import torchvision

        m = torchvision.models.mobilenet_v3_small(weights=None, num_classes=10)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def convnext_tiny():
        import torchvision

        m = torchvision.models.convnext_tiny(weights=None, num_classes=10)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    # ---- Tier 1: audio ------------------------------------------------
    def whisper_encoder():
        from transformers.models.whisper import WhisperConfig, WhisperModel

        cfg = WhisperConfig(
            vocab_size=128, num_mel_bins=80, encoder_layers=1,
            encoder_attention_heads=4, decoder_layers=1,
            decoder_attention_heads=4, decoder_ffn_dim=128,
            encoder_ffn_dim=128, d_model=64, max_source_positions=64,
            max_target_positions=32, use_cache=False, dropout=0.0,
            attention_dropout=0.0, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, decoder_start_token_id=1,
        )
        enc = WhisperModel(cfg).get_encoder()

        class _WhisperIn(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m(input_features=x).last_hidden_state

        _init(enc)
        return _WhisperIn(enc), (torch.randn(1, 80, 128),)

    def ast_encoder():
        from transformers.models.audio_spectrogram_transformer import ASTConfig, ASTModel

        cfg = ASTConfig(
            hidden_size=64, num_hidden_layers=1, num_attention_heads=4,
            intermediate_size=128, num_mel_bins=64, max_length=64,
            patch_size=8, frequency_stride=8, time_stride=8,
            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        )
        m = ASTModel(cfg)

        class _AstIn(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner(input_values=x).last_hidden_state

        _init(m)
        return _AstIn(m), (torch.randn(1, 64, 64),)

    def videomae_mini():
        from transformers import VideoMAEConfig, VideoMAEModel

        cfg = VideoMAEConfig(
            image_size=16, patch_size=4, num_channels=3, num_frames=4,
            tubelet_size=2, hidden_size=32, num_hidden_layers=1,
            num_attention_heads=4, intermediate_size=64, use_mean_pooling=True,
        )
        m = VideoMAEModel(cfg)

        class _VideoIn(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner(pixel_values=x).last_hidden_state

        _init(m)
        return _VideoIn(m), (torch.randn(1, 4, 3, 16, 16),)

    def donut_swin():
        from transformers import DonutSwinConfig, DonutSwinModel

        cfg = DonutSwinConfig(
            image_size=32, patch_size=4, num_channels=3, embed_dim=16,
            depths=[1, 1], num_heads=[1, 1], window_size=4, mlp_ratio=2.0,
            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
            drop_path_rate=0.0, use_absolute_embeddings=False,
        )
        m = DonutSwinModel(cfg)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    # ---- Tier 2: 3D / RNN / MoE / SSM / dynamic output ------------------
    def conv3d_small():
        return _Conv3dSmall(), (torch.randn(1, 2, 6, 7, 9),)

    def lstm_small():
        return _LstmSmall(), (torch.randn(2, 7, 16),)

    def gru_small():
        return _GruSmall(), (torch.randn(2, 7, 16),)

    def mixtral_moe_l1():
        from transformers import MixtralConfig, MixtralModel

        cfg = MixtralConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=64,
        )
        m = MixtralModel(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def mamba_l1():
        from transformers import MambaConfig, MambaModel

        cfg = MambaConfig(
            vocab_size=128, hidden_size=64, state_size=8,
            num_hidden_layers=1, expand=2, conv_kernel=4,
        )
        m = MambaModel(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def dynamic_nonzero():
        return _NonZeroDynamic(), (torch.randn(2, 4),)

    # ---- Z28: 现代 LLM / 多模态 / CNN / 音频新架构 ----------------------
    def qwen3_l1():
        from transformers import Qwen3Config, Qwen3Model

        cfg = Qwen3Config(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=64,
        )
        m = Qwen3Model(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def gemma2_l1():
        from transformers import Gemma2Config, Gemma2Model

        cfg = Gemma2Config(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=64,
        )
        m = Gemma2Model(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def gemma3_text_l1():
        from transformers import Gemma3TextConfig, Gemma3TextModel

        cfg = Gemma3TextConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=64,
        )
        m = Gemma3TextModel(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def phi3_l1():
        from transformers import Phi3Config, Phi3Model

        cfg = Phi3Config(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64, pad_token_id=0,
        )
        m = Phi3Model(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def deepseek_v3_l1():
        from transformers import DeepseekV3Config, DeepseekV3Model

        cfg = DeepseekV3Config(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            moe_intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=4,
            n_routed_experts=2, n_shared_experts=1, num_experts_per_tok=1,
            n_group=1, topk_group=1, first_k_dense_replace=0,
            kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8,
            qk_nope_head_dim=8, qk_head_dim=16, head_dim=8, v_head_dim=16,
            max_position_embeddings=64,
        )
        m = DeepseekV3Model(cfg)
        _init(m)
        return _IdsLastHidden(m, use_cache=True), (torch.randint(0, 128, (1, 8)),)

    def dinov2_small():
        from transformers import Dinov2Config, Dinov2Model

        cfg = Dinov2Config(
            image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=1,
            num_attention_heads=2, mlp_ratio=2, num_channels=3,
        )
        m = Dinov2Model(cfg)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def siglip_vision():
        from transformers import SiglipVisionConfig, SiglipVisionModel

        cfg = SiglipVisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, image_size=32, patch_size=8,
        )
        m = SiglipVisionModel(cfg)
        _init(m)

        class _W(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner(pixel_values=x).last_hidden_state
        return _W(m), (torch.randn(1, 3, 32, 32),)

    def segformer_small():
        from transformers import SegformerConfig, SegformerModel

        cfg = SegformerConfig(
            num_channels=3, num_encoder_blocks=2,
            depths=[1, 1], sr_ratios=[2, 1], hidden_sizes=[16, 32],
            patch_sizes=[7, 3], strides=[4, 2], num_attention_heads=[1, 2],
            mlp_ratios=[2, 2], image_size=32,
        )
        m = SegformerModel(cfg)
        _init(m)

        class _W(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner(pixel_values=x).last_hidden_state[0]
        return _W(m), (torch.randn(1, 3, 32, 32),)

    def efficientnet_b0():
        import torchvision

        m = torchvision.models.efficientnet_b0(weights=None, num_classes=10)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def densenet121():
        import torchvision

        m = torchvision.models.densenet121(weights=None, num_classes=10)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def shufflenet_v2_small():
        import torchvision

        m = torchvision.models.shufflenet_v2_x0_5(weights=None, num_classes=10)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def squeezenet1_1():
        import torchvision

        m = torchvision.models.squeezenet1_1(weights=None, num_classes=10)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def regnet_y400mf():
        import torchvision

        m = torchvision.models.regnet_y_400mf(weights=None, num_classes=10)
        _init(m)
        return _TensorOut(m), (torch.randn(1, 3, 32, 32),)

    def whisper_decoder_l1():
        from transformers import WhisperConfig, WhisperModel

        cfg = WhisperConfig(
            vocab_size=128, num_mel_bins=80, encoder_layers=1,
            encoder_attention_heads=4, decoder_layers=1,
            decoder_attention_heads=4, decoder_ffn_dim=128,
            encoder_ffn_dim=128, d_model=64, max_source_positions=64,
            max_target_positions=32, use_cache=False, dropout=0.0,
            attention_dropout=0.0, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, decoder_start_token_id=1,
        )
        dec = WhisperModel(cfg).get_decoder()

        class _WD(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.d = d

            def forward(self, ids, enc):
                return self.d(
                    input_ids=ids, encoder_hidden_states=enc, use_cache=False,
                ).last_hidden_state
        _init(dec)
        return _WD(dec), (
            torch.randint(0, 128, (1, 4)), torch.randn(1, 8, 64),
        )

    def wav2vec2_small():
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        cfg = Wav2Vec2Config(
            hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=64, conv_dim=(16, 16), conv_stride=(2, 2),
            conv_kernel=(3, 3), num_feat_extract_layers=2,
            do_stable_layer_norm=False, layer_norm_eps=1e-5,
            hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
            feat_extract_dropout=0.0,
        )
        m = Wav2Vec2Model(cfg)
        _init(m)

        class _W(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner(input_values=x).last_hidden_state
        return _W(m), (torch.randn(1, 128),)

    return [
        CoverageCase("t0_sdxl_vae_resblock", 0, "sdxl_vae", "VAE ResBlock Conv/GN/SiLU/residual", simple_builder(t0_resblock)),
        CoverageCase("t0_sdxl_vae_attention", 0, "sdxl_vae", "VAE GroupNorm/Linear/MatMul/Softmax attention", simple_builder(t0_vae_attn)),
        CoverageCase("t0_sdxl_clip_block", 0, "sdxl_clip", "CLIP Linear/LayerNorm/GELU block", simple_builder(t0_clip_block)),
        CoverageCase("t0_sdxl_unet_conv", 0, "sdxl_unet", "UNet Conv/GroupNorm/SiLU/Resize", simple_builder(t0_unet_block)),
        CoverageCase("t1_llama_l1", 1, "llama", "Llama decoder layer (RMSNorm/RoPE/GQA)", llama_l1),
        CoverageCase("t1_qwen2_l1", 1, "qwen2", "Qwen2 decoder layer", qwen2_l1),
        CoverageCase("t1_mistral_l1", 1, "mistral", "Mistral decoder layer (sliding window config)", mistral_l1),
        CoverageCase("t1_gemma_l1", 1, "gemma", "Gemma decoder layer (GeGLU)", gemma_l1),
        CoverageCase("t1_phi_l1", 1, "phi", "Phi decoder layer (partial RoPE)", phi_l1),
        CoverageCase("t1_bert_l1", 1, "bert", "BERT encoder layer", bert_l1),
        CoverageCase("t1_clip_text_l1", 1, "clip_text", "CLIP text encoder", clip_text_l1),
        CoverageCase("t1_bart_decoder_l1", 1, "bart", "BART decoder layer with cross-attention", bart_decoder_l1),
        CoverageCase("t1_vit_small", 1, "vit", "torchvision ViT tiny 32x32", vit_small),
        CoverageCase("t1_swin_small", 1, "swin", "torchvision Swin tiny 32x32", swin_small),
        CoverageCase("t1_resnet18_small", 1, "resnet", "torchvision ResNet18 32x32", resnet18_small),
        CoverageCase("t1_mobilenet_v3_small", 1, "mobilenet", "torchvision MobileNetV3-Small 32x32", mobilenet_v3_small),
        CoverageCase("t1_convnext_tiny", 1, "convnext", "torchvision ConvNeXt-Tiny 32x32", convnext_tiny),
        CoverageCase("t1_whisper_encoder", 1, "whisper", "Whisper encoder tiny", whisper_encoder),
        CoverageCase("t1_ast_encoder", 1, "ast", "Audio Spectrogram Transformer tiny", ast_encoder),
        CoverageCase("t1_videomae_mini", 1, "videomae", "VideoMAE tiny 3D tubelet", videomae_mini),
        CoverageCase("t1_donut_swin", 1, "donut", "DonutSwin OCR/document encoder tiny", donut_swin),
        CoverageCase("t2_conv3d_small", 2, "conv3d", "Conv3d/MaxPool3d/ReduceMean", conv3d_small),
        CoverageCase("t2_lstm_small", 2, "lstm", "nn.LSTM sequence model", lstm_small),
        CoverageCase("t2_gru_small", 2, "gru", "nn.GRU sequence model", gru_small),
        CoverageCase("t2_mixtral_moe_l1", 2, "mixtral", "Mixtral MoE decoder layer", mixtral_moe_l1),
        CoverageCase("t2_mamba_l1", 2, "mamba", "Mamba SSM layer", mamba_l1),
        CoverageCase("t2_dynamic_nonzero", 2, "dynamic_output", "data-dependent nonzero output boundary", dynamic_nonzero),
        CoverageCase("t2_edge_leakyrelu_alpha", 2, "semantics_edge", "LeakyReLU non-default negative_slope=0.2", simple_builder(lambda: (_LeakyAlpha(), (torch.randn(2, 5, 7),)))),
        CoverageCase("t2_edge_elu_alpha", 2, "semantics_edge", "ELU non-default alpha=0.5", simple_builder(lambda: (_EluAlpha(), (torch.randn(2, 5, 7),)))),
        CoverageCase("t2_edge_conv_groups_dilation", 2, "semantics_edge", "Conv2d groups=2 + dilation=2", simple_builder(lambda: (_ConvGroupsDilation(), (torch.randn(1, 4, 9, 11),)))),
        CoverageCase("t2_edge_conv_transpose", 2, "semantics_edge", "ConvTranspose2d stride=2 output_padding=1", simple_builder(lambda: (_ConvTransposeEdge(), (torch.randn(1, 4, 7, 9),)))),
        CoverageCase("t2_edge_pool_ceil", 2, "semantics_edge", "MaxPool2d ceil_mode + padding", simple_builder(lambda: (_PoolCeil(), (torch.randn(1, 4, 9, 11),)))),
        CoverageCase("t2_edge_pad_reflect", 2, "semantics_edge", "Pad reflect mode", simple_builder(lambda: (_PadReflect(), (torch.randn(1, 4, 9, 11),)))),
        CoverageCase("t2_edge_upsample_bilinear", 2, "semantics_edge", "Resize bilinear align_corners=False", simple_builder(lambda: (_UpsampleBilinear(), (torch.randn(1, 4, 7, 9),)))),
        CoverageCase("t2_edge_reduce_tuple_keepdim", 2, "semantics_edge", "ReduceSum multi-axis with keepdim", simple_builder(lambda: (_ReduceTuple(), (torch.randn(2, 3, 4, 5),)))),
        CoverageCase("t2_edge_layernorm_eps", 2, "semantics_edge", "LayerNorm non-default eps", simple_builder(lambda: (_LayerNormEps(), (torch.randn(2, 3, 32),)))),
        CoverageCase("t2_edge_slice_step", 2, "semantics_edge", "Slice negative/step indexing", simple_builder(lambda: (_SliceStep(), (torch.randn(1, 8, 9, 11),)))),
        CoverageCase("t1_qwen3_l1", 1, "qwen3", "Qwen3 decoder layer", qwen3_l1),
        CoverageCase("t1_gemma2_l1", 1, "gemma2", "Gemma2 decoder layer (sliding/softcap)", gemma2_l1),
        CoverageCase("t1_gemma3_text_l1", 1, "gemma3_text", "Gemma3 text decoder layer", gemma3_text_l1),
        CoverageCase("t1_phi3_l1", 1, "phi3", "Phi3 decoder layer (long RoPE)", phi3_l1),
        CoverageCase("t1_deepseek_v3_l1", 1, "deepseek_v3", "DeepseekV3 MLA + MoE decoder layer", deepseek_v3_l1),
        CoverageCase("t1_dinov2_small", 1, "dinov2", "DINOv2 vision encoder tiny", dinov2_small),
        CoverageCase("t1_siglip_vision", 1, "siglip", "SigLIP vision encoder tiny", siglip_vision),
        CoverageCase("t1_segformer_small", 1, "segformer", "SegFormer hierarchical encoder tiny", segformer_small),
        CoverageCase("t1_efficientnet_b0", 1, "efficientnet", "torchvision EfficientNet-B0 32x32", efficientnet_b0),
        CoverageCase("t1_densenet121", 1, "densenet", "torchvision DenseNet121 32x32", densenet121),
        CoverageCase("t1_shufflenet_v2_small", 1, "shufflenet", "torchvision ShuffleNetV2-x0.5 32x32", shufflenet_v2_small),
        CoverageCase("t1_squeezenet1_1", 1, "squeezenet", "torchvision SqueezeNet1.1 32x32", squeezenet1_1),
        CoverageCase("t1_regnet_y400mf", 1, "regnet", "torchvision RegNetY-400MF 32x32", regnet_y400mf),
        CoverageCase("t1_whisper_decoder_l1", 1, "whisper_decoder", "Whisper decoder layer with cross-attention", whisper_decoder_l1),
        CoverageCase("t1_wav2vec2_small", 1, "wav2vec2", "Wav2Vec2 waveform encoder tiny", wav2vec2_small),
    ]


def get_cases(tiers: set[int] | None = None, ids: list[str] | None = None) -> list[CoverageCase]:
    cases = _build_cases()
    if tiers:
        cases = [c for c in cases if c.tier in tiers]
    if ids:
        wanted = {x.strip() for x in ids if x.strip()}
        cases = [c for c in cases if c.id in wanted]
    return cases


__all__ = ["CoverageCase", "get_cases"]