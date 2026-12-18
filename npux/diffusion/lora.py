"""LoRA 合并：把 kohya / diffusers 两种键名的 LoRA 增量加进 LDM 权重。

为什么自己写：ComfyUI 的 `load_lora_for_models` 只能整模型替换，
而我们要在「按段 mmap 取权重」的编译 worker 里就地加增量（父进程不持权重）。

键名归一化靠 checkpoint 自己的键表（去掉点/下划线再比），不靠猜：
  * LDM 直写：`lora_unet_input_blocks_4_1_proj_in`（tsukifox 这类 sd-scripts 出的）
  * diffusers：`lora_unet_down_blocks_1_resnets_0_conv1`（Hyper-SDXL 这类），先过 ldm_name()
"""

from __future__ import annotations

import torch
from safetensors import safe_open

# resnet 内部：diffusers 名 → LDM 名
_RES = {
    "norm1": "in_layers.0",
    "conv1": "in_layers.2",
    "time_emb_proj": "emb_layers.1",
    "norm2": "out_layers.0",
    "conv2": "out_layers.3",
    "conv_shortcut": "skip_connection",
}

_DOWN_BASE = {0: (1, 3), 1: (4, 6), 2: (7, None)}   # down_blocks i → (input_blocks 起点, downsampler)
_UP_BASE = {0: 0, 1: 3, 2: 6}                       # up_blocks i → output_blocks 起点


def ldm_name(name):
    """diffusers 模块路径 → LDM 模块路径（点分，不含 .weight）。认不出返回 None。"""
    p = name.split(".")

    if p[0] == "down_blocks" and len(p) >= 4:
        i, kind = int(p[1]), p[2]
        base = _DOWN_BASE.get(i, (None, None))[0]
        if base is None:
            return None
        if kind == "resnets":
            sub = _RES.get(p[4])
            return None if sub is None else f"input_blocks.{base + int(p[3])}.0.{sub}" + "".join("." + x for x in p[5:])
        if kind == "attentions":
            return f"input_blocks.{base + int(p[3])}.1." + ".".join(p[4:])
        if kind == "downsamplers":
            d = _DOWN_BASE[i][1]
            return None if d is None else f"input_blocks.{d}.0.op"
        return None

    if p[0] == "mid_block" and len(p) >= 3:
        if p[1] == "resnets":
            sub = _RES.get(p[3]) if len(p) > 3 else None
            return None if sub is None else f"middle_block.{0 if int(p[2]) == 0 else 2}.{sub}" + "".join("." + x for x in p[4:])
        if p[1] == "attentions":
            return "middle_block.1." + ".".join(p[3:])
        return None

    if p[0] == "up_blocks" and len(p) >= 4:
        i, kind = int(p[1]), p[2]
        base = _UP_BASE.get(i)
        if base is None:
            return None
        if kind == "resnets":
            sub = _RES.get(p[4])
            return None if sub is None else f"output_blocks.{base + int(p[3])}.0.{sub}" + "".join("." + x for x in p[5:])
        if kind == "attentions":
            return f"output_blocks.{base + int(p[3])}.1." + ".".join(p[4:])
        if kind == "upsamplers":
            return f"output_blocks.{base + 2}.2.conv"
        return None

    return None


def _norm(s):
    return s.replace(".", "").replace("_", "").lower()


# 复合词表：切下划线时不能把它们拆开
_COMPOUND = sorted([
    "down_blocks", "up_blocks", "input_blocks", "output_blocks", "middle_block", "mid_block",
    "transformer_blocks", "resnets", "attentions", "downsamplers", "upsamplers",
    "time_emb_proj", "conv_shortcut", "skip_connection", "in_layers", "out_layers", "emb_layers",
    "to_q", "to_k", "to_v", "to_out", "proj_in", "proj_out", "norm1", "norm2", "norm3",
    "conv1", "conv2", "ff", "net", "proj", "op", "conv", "weight",
], key=len, reverse=True)


def _tokenize(stem):
    """`down_blocks_1_resnets_0_conv1` → `down_blocks.1.resnets.0.conv1`。"""
    out, i = [], 0
    while i < len(stem):
        for tok in _COMPOUND:
            if stem.startswith(tok, i) and (i + len(tok) == len(stem) or stem[i + len(tok)] == "_"):
                out.append(tok)
                i += len(tok)
                break
        else:
            j = stem.find("_", i)
            j = len(stem) if j < 0 else j
            out.append(stem[i:j])
            i = j
        if i < len(stem) and stem[i] == "_":
            i += 1
    return ".".join(out)


def stem_to_ldm(stem):
    """LoRA 的 stem（已去掉 lora_unet_）→ LDM 模块路径。"""
    path = _tokenize(stem)
    if path.split(".")[0] in ("down_blocks", "up_blocks", "mid_block"):
        path = ldm_name(path) or path
    # diffusers 的 `to_out` 在 LDM 里是 `to_out.0`（Sequential 套 Linear）
    if path.endswith(".to_out"):
        path += ".0"
    return path


class LoraSet:
    """一组 (路径, 强度)。按 checkpoint 的真实键名查增量。"""

    def __init__(self, specs, ckpt_stems):
        self.files = []
        self.index = {}                      # 真实 stem（不含 .weight）→ [(file_idx, lora_prefix)]
        norm2stem = {_norm(s): s for s in ckpt_stems}

        for path, strength in specs:
            f = safe_open(path, framework="pt")
            fi = len(self.files)
            self.files.append((f, float(strength)))
            for k in f.keys():
                if not k.endswith(".lora_down.weight"):
                    continue
                stem = k[: -len(".lora_down.weight")]
                cand = stem[len("lora_unet_"):] if stem.startswith("lora_unet_") else stem
                mapped = stem_to_ldm(cand) or cand
                real = norm2stem.get(_norm(mapped))
                if real is None:
                    continue
                self.index.setdefault(real, []).append((fi, stem))

    def has(self, stem):
        return stem in self.index

    def delta(self, stem, base_shape, mode="comfy"):
        """返回该权重的 LoRA 增量，默认按 ComfyUI 的口径算。

        mode="comfy"：直接拿文件里的原始 dtype 做 `up @ down`（Hyper 是 f32、tsukifox 是 bf16），
        再把增量舍入到 f16 —— 这就是 ComfyUI `calculate_weight` 干的事
        （`weight += strength * cast_to(diff, weight.dtype)`），能逐位复现它的合并结果。
        mode="f32"：全程 f32，只用于精度对照。
        """
        hits = self.index.get(stem)
        if not hits:
            return None
        out = None
        for fi, pre in hits:
            f, strength = self.files[fi]
            down = f.get_tensor(pre + ".lora_down.weight")
            up = f.get_tensor(pre + ".lora_up.weight")
            alpha = f.get_tensor(pre + ".alpha").float().item() if (pre + ".alpha") in f.keys() else float(down.shape[0])
            scale = alpha / down.shape[0] * strength
            # 卷积的 up 是 (out, rank, 1, 1)、down 是 (rank, in, k, k)，都先压平
            dt = torch.float32 if mode == "f32" else down.dtype
            if mode != "f32" and down.dtype != torch.float32:
                # torch CPU 上 bf16/f16 GEMM 没有快速内核（单个 10240×1280 的
                # rank-32 增量要 0.8s+）；转 f32 用 BLAS 算，再舍入回原 dtype，
                # 保持与 ComfyUI "先得到原 dtype 的 diff 再乘 scale" 口径一致。
                d2 = down.reshape(down.shape[0], -1).float()
                u2 = up.reshape(up.shape[0], -1).float()
                if u2.shape[1] != d2.shape[0]:
                    raise ValueError(f"LoRA 形状不匹配 {pre}: up {tuple(up.shape)} down {tuple(down.shape)}")
                d = (u2 @ d2).reshape(base_shape).to(down.dtype) * scale
            else:
                d2 = down.to(dt).reshape(down.shape[0], -1)
                u2 = up.to(dt).reshape(up.shape[0], -1)
                if u2.shape[1] != d2.shape[0]:
                    raise ValueError(f"LoRA 形状不匹配 {pre}: up {tuple(up.shape)} down {tuple(down.shape)}")
                d = (u2 @ d2).reshape(base_shape) * scale
            if mode != "f32":
                d = d.to(torch.float16)
            out = d if out is None else out + d
        return out

    def __len__(self):
        return len(self.index)