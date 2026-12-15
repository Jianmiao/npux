import numpy as np, torch
from npuforge.diffusion.unet import load_sdxl_unet
from npuforge.diffusion import segments as S
from safetensors import safe_open
CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
with safe_open(CKPT, framework="pt") as f:
    m = load_sdxl_unet(f)
pipe = S.NpuPipeline(m, latent=8)
print("segs:", [(s[0], s[7]) for s in pipe.segs if s[3]=="head"])
