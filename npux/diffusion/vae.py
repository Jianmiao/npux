"""SDXL VAE 解码：原生精度（不模拟）。

权重直接从 checkpoint 读，不写任何中间文件；计算图就是 LDM 那套
（conv_in → mid(res+attn) → up.3/2/1/0 → norm_out → conv_out）。

精度是构造参数：`torch.bfloat16` / `torch.float16` / `torch.float32`。
原生 bf16 走 GPU 的 bf16 通路，没有掩尾数、没有额外的量化/反量化算子，
所以速度和 f16 基本持平（历史 dtype 实测见 docs/roadmap.md）。

    from npux.diffusion.vae import VaeDecoder
    dec = VaeDecoder(dtype="bfloat16")
    img = dec.decode(z)          # z: (1,4,h/8,w/8)，返回 (1,3,h,w) 的 [-1,1]
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors import safe_open

DEFAULT_CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
                r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
DEC_PREFIX = "first_stage_model.decoder."
GN_EPS = 1e-6       # LDM VAE 用的是 1e-6

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
# 用户拍板：VAE 解码默认 bf16。NPU 上没有 bf16 通路，所以这一段跑在 GPU 上；
# 选择 bf16 是出图观感偏好，不是数值最优（f16 更贴 f32，但两者差异肉眼不可见）。
DEFAULT_DTYPE = "bfloat16"


def _dev(name: str | None = None) -> torch.device:
    name = name or ("xpu" if torch.xpu.is_available() else "cpu")
    return torch.device(name)


@dataclass
class DecodeTiming:
    dtype: str
    seconds: float
    peak_gb: float


class VaeDecoder:
    """只加载解码器部分的权重，按目标 dtype 常驻。"""

    def __init__(self, ckpt: str = DEFAULT_CKPT, device: str | None = None,
                 dtype: str = DEFAULT_DTYPE):
        if dtype not in DTYPES:
            raise ValueError(f"不支持的 dtype {dtype}，可选 {list(DTYPES)}")
        self.dev = _dev(device)
        self.dtype = dtype
        self.tdtype = DTYPES[dtype]
        self.w: dict[str, torch.Tensor] = {}
        want = DEC_PREFIX
        pq = "first_stage_model.post_quant_conv."
        with safe_open(ckpt, framework="pt") as f:
            for k in f.keys():
                if k.startswith(want):
                    self.w[k[len(want):]] = f.get_tensor(k).to(self.dev, self.tdtype)
                elif k.startswith(pq):
                    self.w["post_quant_conv." + k[len(pq):]] = f.get_tensor(k).to(self.dev, self.tdtype)

    # --- 基础件 ---------------------------------------------------------
    def conv(self, x, name, pad=1):
        return F.conv2d(x, self.w[name + ".weight"], self.w[name + ".bias"],
                        stride=1, padding=pad)

    def gn(self, x, name, groups=32):
        return F.group_norm(x, groups, self.w[name + ".weight"],
                            self.w[name + ".bias"], GN_EPS)

    def resnet(self, x, p):
        h = self.conv(F.silu(self.gn(x, p + ".norm1")), p + ".conv1")
        h = self.conv(F.silu(self.gn(h, p + ".norm2")), p + ".conv2")
        if p + ".nin_shortcut.weight" in self.w:
            x = self.conv(x, p + ".nin_shortcut", pad=0)
        return x + h

    def attn(self, x, p, chunk=1024):
        h = self.gn(x, p + ".norm")
        q = self.conv(h, p + ".q", pad=0)
        k = self.conv(h, p + ".k", pad=0)
        v = self.conv(h, p + ".v", pad=0)
        b, c, hh, ww = q.shape
        q = q.reshape(b, c, -1).permute(0, 2, 1)
        k = k.reshape(b, c, -1)
        v = v.reshape(b, c, -1).permute(0, 2, 1)
        scale = c ** -0.5
        outs = []
        for i in range(0, q.shape[1], chunk):   # 分块，避免 S×S 全物化
            logits = torch.bmm(q[:, i:i + chunk], k) * scale
            outs.append(torch.bmm(torch.softmax(logits, dim=2), v))
        h_ = torch.cat(outs, dim=1).permute(0, 2, 1).reshape(b, c, hh, ww)
        return x + self.conv(h_, p + ".proj_out", pad=0)

    def upsample(self, x, p):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x, p + ".conv")

    # --- 主入口 ---------------------------------------------------------
    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z 可以是 CPU 上的 float32；这里按需搬到设备、转成目标精度。"""
        h = z.to(self.dev, self.tdtype)
        if "post_quant_conv.weight" in self.w:
            h = self.conv(h, "post_quant_conv", pad=0)
        h = self.conv(h, "conv_in")
        h = self.resnet(h, "mid.block_1")
        h = self.attn(h, "mid.attn_1")
        h = self.resnet(h, "mid.block_2")
        for blk in ("up.3", "up.2", "up.1", "up.0"):
            for i in (0, 1, 2):
                h = self.resnet(h, f"{blk}.block.{i}")
            if f"{blk}.upsample.conv.weight" in self.w:
                h = self.upsample(h, f"{blk}.upsample")
        h = F.silu(self.gn(h, "norm_out"))
        return self.conv(h, "conv_out")

    def timed_decode(self, z: torch.Tensor) -> tuple[torch.Tensor, DecodeTiming]:
        if self.dev.type == "xpu":
            torch.xpu.reset_peak_memory_stats()
        import time
        t0 = time.perf_counter()
        y = self.decode(z)
        if self.dev.type == "xpu":
            torch.xpu.synchronize()
            peak = torch.xpu.max_memory_allocated() / 2 ** 30
        else:
            peak = 0.0
        return y, DecodeTiming(self.dtype, time.perf_counter() - t0, peak)