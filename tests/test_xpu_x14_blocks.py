"""X14：整块结构（block）在真实 NPU 上的数值对拍。

探针（`bench/x14_block_probe.py`）只证明「能整块切分下沉」，这里补一层真实执行：
每个 block 用 `TorchExportRunner` 编译到 NPU 跑一遍，与 eager 结果对拍。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npux.frontend.torch_export import TorchExportRunner  # noqa: E402

torch.set_num_threads(1)


def _require_npu():
    from npux.backends.npu import NpuBackend

    backend = NpuBackend()
    if not backend.available():
        pytest.skip("NPU 不可用")
    return backend


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    denom = a.norm() * b.norm()
    if float(denom) == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float((a @ b) / (denom + 1e-12))


def _run(module, args, *, cos_min=0.999, maxabs_max=1e-2):
    backend = _require_npu()
    with torch.no_grad():
        ref = module(*args)
    runner = TorchExportRunner.from_module(module, args, backend=backend, fallback_device="cpu")
    try:
        runner.compile()
        assert not runner.plan.fallback_nodes, runner.plan.fallback_nodes
        out = runner.run(*args)
        assert out.shape == ref.shape, (out.shape, ref.shape)
        c = _cos(out, ref)
        assert c >= cos_min, f"cos={c:.7f}"
        m = float((out.float() - ref.float()).abs().max())
        assert m <= maxabs_max, f"maxabs={m:.3e}"
        return out, ref
    finally:
        runner.close()


class _ResnetBasicBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(8, 8, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(8)
        self.c2 = nn.Conv2d(8, 8, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(8)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + x)


class _TransformerLayer(nn.Module):
    def __init__(self, d=16, heads=2):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.heads = heads

    def forward(self, x):
        b, n, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = torch.softmax(q @ k.transpose(-1, -2) / (d // self.heads) ** 0.5, dim=-1)
        h = (att @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(h)
        h = self.ln2(x)
        h = self.fc2(F.gelu(self.fc1(h)))
        return x + h


class _SdxlResnetBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(8, 8, 3, padding=1)
        self.c2 = nn.Conv2d(8, 8, 3, padding=1)
        self.emb = nn.Linear(8, 8)

    def forward(self, x, emb):
        h = F.silu(x)
        h = self.c1(h)
        h = h + self.emb(emb)[:, :, None, None]
        h = F.silu(h)
        h = self.c2(h)
        return x + h


class _SwiGluMlp(nn.Module):
    def __init__(self, d=16, f=32):
        super().__init__()
        self.gate = nn.Linear(d, f, bias=False)
        self.up = nn.Linear(d, f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _SeBlock(nn.Module):
    def __init__(self, c=8):
        super().__init__()
        self.fc1 = nn.Linear(c, c // 2)
        self.fc2 = nn.Linear(c // 2, c)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))[:, :, None, None]
        return x * s


class _Sdpa3D(nn.Module):
    """SDXL/DiT 常见的 3D SDPA：(B,L,E)，X14 新支持。"""

    def __init__(self, d=16):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)

    def forward(self, x):
        return F.scaled_dot_product_attention(self.q(x), self.k(x), self.v(x))


def test_resnet_basic_block_all_npu():
    _run(_ResnetBasicBlock().eval(), (torch.randn(2, 8, 8, 8),))


def test_transformer_layer_all_npu():
    _run(_TransformerLayer().eval(), (torch.randn(2, 6, 16),))


def test_sdxl_resnet_block_all_npu():
    _run(_SdxlResnetBlock().eval(), (torch.randn(2, 8, 8, 8), torch.randn(2, 8)))


def test_swiglu_mlp_all_npu():
    _run(_SwiGluMlp().eval(), (torch.randn(2, 6, 16),))


def test_se_block_all_npu():
    _run(_SeBlock().eval(), (torch.randn(2, 8, 8, 8),))


def test_sdpa_3d_all_npu():
    out, _ = _run(_Sdpa3D().eval(), (torch.randn(2, 6, 16),))
    assert out.shape == (2, 6, 16)

class _BertMaskedAttention(nn.Module):
    """4D additive mask（buffer 常量）的 self-attention。"""

    def __init__(self, d=16):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        m = torch.zeros(1, 1, 1, 6)
        m[..., -1] = -10000.0
        self.register_buffer("mask", m, persistent=False)

    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        att = torch.softmax(q @ k.transpose(-1, -2) / 4.0 + self.mask, dim=-1)
        return att @ v


def test_bert_masked_attention_all_npu():
    _run(_BertMaskedAttention().eval(), (torch.randn(2, 6, 16),))

class _InplaceMaskAttention(nn.Module):
    """`mask[..., -1] = -10000.` 的原地写形态（X15 覆盖点）。"""

    def __init__(self, d: int = 32, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        bsz, length, width = x.shape
        head_dim = width // self.heads
        mask = torch.zeros(1, 1, 1, length)
        mask[:, :, :, -1] = -10000.0
        q = self.q(x).view(bsz, length, self.heads, head_dim).transpose(1, 2)
        k = self.k(x).view(bsz, length, self.heads, head_dim).transpose(1, 2)
        v = self.v(x).view(bsz, length, self.heads, head_dim).transpose(1, 2)
        attn = torch.softmax(q @ k.transpose(-1, -2) / (head_dim ** 0.5) + mask, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(bsz, length, width)
        return self.proj(out)


def test_inplace_mask_attention_all_npu():
    """X15：常量视图原地写（zeros→select→fill_）折叠进常量，整块全 NPU 且数值正确。"""
    torch.manual_seed(0)
    module = _InplaceMaskAttention().eval()
    x = torch.randn(2, 6, 32)
    _run(module, (x,), cos_min=0.9999, maxabs_max=5e-3)
