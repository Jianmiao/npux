"""X14 整块结构探针：以真实模型的**整块**（block）为单位测「整块能否全落 NPU」。

X13 已经按单算子把真实用法覆盖到 98.4%，但真实模型的风险不在单个算子，而在
「多个算子拼成一个 block 之后，还剩下几个节点必须回退」。这一份探针不复用最小用例，
直接构造真实结构：ResNet BasicBlock/Bottleneck、Transformer Encoder Layer（LN+MHA+MLP）、
BERT attention（qkv+bmm+mask+softmax）、SDXL ResnetBlock（silu+conv+time_emb）、
SDXL attention block、whisper encoder conv（conv1d+gelu）、LLM MLP（gate/up/silu/down）、
depthwise-separable（MobileNetV3）、SE block（全局池化+fc+sigmoid+mul）、GroupNorm 卷积块。

口径与 X7/X13 一致（只切分、不编译）：
``all_npu`` = 整块全落 NPU，``partial`` = 有 NPU 段但仍有回退，``fallback`` = 全回退。

运行：
    .\\.venv\\Scripts\\python.exe bench\\x14_block_probe.py
    .\\.venv\\Scripts\\python.exe bench\\x14_block_probe.py --json docs\\x14_block_probe.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from x7_op_probe import _analyse  # noqa: E402  复用同一套切分分析


def _cases():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResnetBasicBlock(nn.Module):
        """ResNet18/34 的 BasicBlock：conv-bn-relu ×2 + 残差。"""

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

    class ResnetBottleneck(nn.Module):
        """ResNet50 的 Bottleneck（1x1 降维 → 3x3 → 1x1 升维 + 残差）。"""

        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(16, 4, 1, bias=False)
            self.b1 = nn.BatchNorm2d(4)
            self.c2 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
            self.b2 = nn.BatchNorm2d(4)
            self.c3 = nn.Conv2d(4, 16, 1, bias=False)
            self.b3 = nn.BatchNorm2d(16)

        def forward(self, x):
            h = F.relu(self.b1(self.c1(x)))
            h = F.relu(self.b2(self.c2(h)))
            h = self.b3(self.c3(h))
            return F.relu(h + x)

    class TransformerEncoderLayer(nn.Module):
        """BERT/ViT 的 encoder layer：LN → MHA → 残差 → LN → MLP(GELU) → 残差。"""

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

    class BertSelfAttentionMasked(nn.Module):
        """带 4D additive mask 的 self-attention（真实写法：`mask[..., -1] = -10000.`）。

        torch.export 把它导成 `zeros→select→fill_` 的别名链，消费者读的是基张量。
        X15 起把这次原地写烘进常量、fill_ 降成 Slice+Squeeze，整块可全 NPU。
        """

        def __init__(self, d=16, heads=4):
            super().__init__()
            self.heads = heads
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
            self.v = nn.Linear(d, d)

        def forward(self, x):
            bsz, length, width = x.shape
            head_dim = width // self.heads
            mask = torch.zeros(1, 1, 1, length)
            mask[:, :, :, -1] = -10000.0
            q = self.q(x).view(bsz, length, self.heads, head_dim).transpose(1, 2)
            k = self.k(x).view(bsz, length, self.heads, head_dim).transpose(1, 2)
            v = self.v(x).view(bsz, length, self.heads, head_dim).transpose(1, 2)
            att = torch.softmax(q @ k.transpose(-1, -2) / (head_dim ** 0.5) + mask, dim=-1)
            return (att @ v).transpose(1, 2).reshape(bsz, length, width)

    class SdxlResnetBlock(nn.Module):
        """SDXL/Stable Diffusion 的 ResnetBlock2D：silu → conv → (+time_emb) → silu → conv + 残差。"""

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

    class SdxlAttentionBlock(nn.Module):
        """SDXL attention：GN → qkv → SDPA → proj + 残差。"""

        def __init__(self):
            super().__init__()
            self.gn = nn.GroupNorm(2, 8)
            self.qkv = nn.Linear(8, 24)
            self.proj = nn.Linear(8, 8)

        def forward(self, x):
            b, c, hh, ww = x.shape
            t = self.gn(x).view(b, c, hh * ww).transpose(1, 2)
            qkv = self.qkv(t).view(b, hh * ww, 3, c).permute(2, 0, 1, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]
            o = F.scaled_dot_product_attention(q, k, v)
            o = self.proj(o).transpose(1, 2).view(b, c, hh, ww)
            return x + o

    class WhisperEncoderConv(nn.Module):
        """whisper encoder 前两层：conv1d(k=3,p=1) → GELU → conv1d(stride=2) → GELU。"""

        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv1d(8, 8, 3, padding=1)
            self.c2 = nn.Conv1d(8, 8, 3, stride=2, padding=1)

        def forward(self, x):
            return F.gelu(self.c2(F.gelu(self.c1(x))))

    class LlmMlp(nn.Module):
        """LLaMA/Qwen 的 SwiGLU MLP：gate/up → silu(gate)*up → down。"""

        def __init__(self, d=16, f=32):
            super().__init__()
            self.gate = nn.Linear(d, f, bias=False)
            self.up = nn.Linear(d, f, bias=False)
            self.down = nn.Linear(f, d, bias=False)

        def forward(self, x):
            return self.down(F.silu(self.gate(x)) * self.up(x))

    class DepthwiseSeparable(nn.Module):
        """MobileNetV3 的 bneck 核心：depthwise 3x3 → BN → hardswish → 1x1 → BN。"""

        def __init__(self):
            super().__init__()
            self.dw = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)
            self.b1 = nn.BatchNorm2d(8)
            self.pw = nn.Conv2d(8, 16, 1, bias=False)
            self.b2 = nn.BatchNorm2d(16)

        def forward(self, x):
            h = F.hardswish(self.b1(self.dw(x)))
            return self.b2(self.pw(h))

    class SeBlock(nn.Module):
        """SE 注意力：global avg pool → fc → relu → fc → sigmoid → 逐通道乘。"""

        def __init__(self, c=8):
            super().__init__()
            self.fc1 = nn.Linear(c, c // 2)
            self.fc2 = nn.Linear(c // 2, c)

        def forward(self, x):
            s = x.mean(dim=(2, 3))
            s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))[:, :, None, None]
            return x * s

    class GroupNormConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.gn = nn.GroupNorm(4, 8)
            self.c = nn.Conv2d(8, 8, 3, padding=1)

        def forward(self, x):
            return self.c(F.silu(self.gn(x)))

    class UpBlock(nn.Module):
        """SDXL up block：nearest 上采样 2× → conv3x3。"""

        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(8, 8, 3, padding=1)

        def forward(self, x):
            return self.c(F.interpolate(x, scale_factor=2, mode="nearest"))

    x_img = lambda: torch.randn(2, 8, 8, 8)
    x_img16 = lambda: torch.randn(2, 16, 8, 8)
    x_tok = lambda: torch.randn(2, 6, 16)
    x_1d = lambda: torch.randn(2, 8, 16)

    return [
        ("resnet", "basic_block", lambda: ResnetBasicBlock(), x_img),
        ("resnet", "bottleneck", lambda: ResnetBottleneck(), x_img16),
        ("transformer", "encoder_layer", lambda: TransformerEncoderLayer(), x_tok),
        ("transformer", "bert_attention_masked", lambda: BertSelfAttentionMasked(), x_tok),
        ("sdxl", "resnet_block", lambda: SdxlResnetBlock(), (x_img, lambda: torch.randn(2, 8))),
        ("sdxl", "attention_block_gn", lambda: SdxlAttentionBlock(), x_img),
        ("whisper", "encoder_conv_stack", lambda: WhisperEncoderConv(), x_1d),
        ("llm", "swiglu_mlp", lambda: LlmMlp(), x_tok),
        ("mobilenet", "depthwise_separable", lambda: DepthwiseSeparable(), x_img),
        ("se", "se_block", lambda: SeBlock(), x_img),
        ("norm", "groupnorm_conv", lambda: GroupNormConv(), x_img),
        ("sdxl", "up_block_nearest_conv", lambda: UpBlock(), x_img),
    ]


def _flatten_inputs(inp):
    """case 的输入可以是单个张量工厂，也可以是 (工厂, 工厂, ...) 的元组。"""
    if isinstance(inp, tuple):
        return tuple(f() for f in inp)
    return (inp(),)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    rows = []
    for group, name, factory, inp in _cases():
        if args.only and args.only not in f"{group}/{name}":
            continue
        info = _analyse(factory(), _flatten_inputs(inp))
        rows.append((group, name, info))

    n_all = n_part = n_fb = n_ex = 0
    for group, name, info in rows:
        tag = f"{group}/{name}"
        if not info.get("export_ok"):
            n_ex += 1
            print(f"[EXPORT_FAIL] {tag:44s} {info.get('export_error')}")
            continue
        total = info.get("nodes", 0)
        npu = info.get("npu_nodes", 0)
        fallback = info.get("fallback_nodes", 0)
        state = "ALL_NPU" if fallback == 0 else ("FALLBACK" if npu == 0 else "PARTIAL")
        if state == "ALL_NPU":
            n_all += 1
        elif state == "PARTIAL":
            n_part += 1
        else:
            n_fb += 1
        ops = sorted({o for v in info.get("lowered_nodes", {}).values() for o in v.split(",") if o})
        line = f"[{state:9s}] {tag:44s} {npu}/{total} nodes"
        if info.get("fallback_reasons"):
            head = list(info["fallback_reasons"].items())[:3]
            line += "  fb=" + "; ".join(f"{k}:{v}" for k, v in head)
        print(line)
        if state == "ALL_NPU":
            print(f"             ir_ops: {', '.join(ops)}")

    cases = len(rows)
    cov = (n_all / cases * 100.0) if cases else 0.0
    print(
        f"\nX14 BLOCK PROBE blocks={cases} all_npu={n_all} partial={n_part} "
        f"fallback={n_fb} export_fail={n_ex} block_coverage={cov:.1f}%"
    )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "cases": cases,
                    "all_npu": n_all,
                    "partial": n_part,
                    "fallback": n_fb,
                    "export_fail": n_ex,
                    "coverage": round(cov, 2),
                    "rows": [
                        {"group": g, "name": n, **{k: v for k, v in i.items() if k != "lowered_nodes"}}
                        for g, n, i in rows
                    ],
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )
        print(f"JSON -> {args.json}")


if __name__ == "__main__":
    main()