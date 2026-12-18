"""把我们的 LoRA 合并结果与 ComfyUI 的 patch 结果逐位对比（stdin 收 ComfyUI 的 base64 npz）。"""

import base64
import io
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from npux.diffusion.lora import LoraSet  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
L = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras"
LORAS = [(L + r"\Hyper-SDXL-8steps-lora.safetensors", 0.8),
         (L + r"\tsukifox_v3_step1200.safetensors", 0.8)]


def main():
    z = np.load(io.BytesIO(base64.b64decode(sys.stdin.read().strip())))
    with safe_open(CKPT, framework="pt") as f:
        stems = [k[len("model.diffusion_model."):-7] for k in f.keys()
                 if k.startswith("model.diffusion_model.") and k.endswith(".weight")]
        ls = LoraSet(LORAS, stems)
        print(f"LoRA 命中 {len(ls)} 个权重项")
        for k in z.files:
            ref = torch.from_numpy(z[k])
            base = f.get_tensor("model.diffusion_model." + k).float()
            stem = k[:-7]
            d = ls.delta(stem, tuple(base.shape))
            mine = base if d is None else base + d
            dd = (mine - ref).abs()
            rel = float(dd.max() / max(float(ref.abs().max()), 1e-9))
            print(f"{k:<58} 有无增量 {'有' if d is not None else '无'}  "
                  f"最大差 {float(dd.max()):.3e}  相对 {rel:.3e}")


if __name__ == "__main__":
    main()