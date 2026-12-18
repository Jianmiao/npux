"""X1 / X6 用的三个微型基准模型：覆盖 Conv+GN+SiLU+Pool、残差块、Attention+MLP。

这些模型不含任何外部图格式或权重文件；权重由标准 ``nn.Module`` 随机初始化，
测试时通过 ``torch.manual_seed`` 固定，全部在内存里走 ``torch.export``。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyNet(nn.Module):
    """Gemm/Relu/Gemm → fallback(sin) → ReduceMean/Add：四基准里的混合路径样本。"""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        y = self.fc2(h)
        s = torch.sin(x).mean(dim=-1, keepdim=True)
        return y + s


class TinyConvBlock(nn.Module):
    """Conv2d → GroupNorm → SiLU → MaxPool2d → Flatten → Linear。"""

    def __init__(self, in_ch: int = 3, hid_ch: int = 8, out_dim: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, hid_ch, 3, stride=1, padding=1)
        self.gn = nn.GroupNorm(2, hid_ch)
        self.fc = nn.Linear(hid_ch * 4 * 4, out_dim)

    def forward(self, x):
        h = self.conv(x)
        h = self.gn(h)
        h = F.silu(h)
        h = F.max_pool2d(h, 2)
        h = h.flatten(1)
        return self.fc(h)


class TinyResBlock(nn.Module):
    """GroupNorm → SiLU → Conv2d → GroupNorm → SiLU → Conv2d + 残差。"""

    def __init__(self, channels: int = 8, groups: int = 2):
        super().__init__()
        self.gn1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, stride=1, padding=1)
        self.gn2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=1, padding=1)

    def forward(self, x):
        h = F.silu(self.gn1(x))
        h = self.conv1(h)
        h = F.silu(self.gn2(h))
        h = self.conv2(h)
        return h + x


class TinyDecoderBlock(nn.Module):
    """LayerNorm → 多头注意力（view/transpose/matmul/div/softmax）→ MLP(GELU)。"""

    def __init__(self, dim: int = 32, heads: int = 4, mlp_dim: int = 64):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, dim)

    def forward(self, x):
        b, t, d = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(scores, dim=-1)
        out = self.o_proj((attn @ v).transpose(1, 2).reshape(b, t, d))
        x = x + out
        h = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h)))
        return x


def bench_example_inputs(name: str, batch: int = 2):
    """返回三个基准模型的默认示例输入（静态 shape）。"""
    import torch

    if name == "TinyNet":
        return (torch.randn(batch, 8),)
    if name == "TinyConvBlock":
        return (torch.randn(batch, 3, 8, 8),)
    if name == "TinyResBlock":
        return (torch.randn(batch, 8, 8, 8),)
    if name == "TinyDecoderBlock":
        return (torch.randn(batch, 8, 32),)
    raise KeyError(name)


BENCH_MODELS = {
    "TinyConvBlock": TinyConvBlock,
    "TinyResBlock": TinyResBlock,
    "TinyDecoderBlock": TinyDecoderBlock,
}

# X2/X6 的四基准集合（含 X0 的 TinyNet 混合路径样本）。
ALL_BENCH_MODELS = {"TinyNet": TinyNet, **BENCH_MODELS}

__all__ = [
    "TinyNet", "TinyConvBlock", "TinyResBlock", "TinyDecoderBlock",
    "BENCH_MODELS", "ALL_BENCH_MODELS", "bench_example_inputs",
]