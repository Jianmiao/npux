"""LoRA 合并真值审计：用 ComfyUI 自己的 LoRAAdapter 逐权重算合并结果，和我们的 LoraSet 比。

之前那版（lora_audit.py）拿 ModelPatcher 的 state_dict 当参考是错的——这个版本的 ComfyUI
把 LoRA 存成惰性 patch，state_dict 里还是没合并的原始权重，所以旧结论「差 1e-3」是伪差。
"""
import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")
sys.path.insert(0, r"E:\Intel NPU推理后端自建")

import numpy as np
import torch
import comfy.sd
import comfy.utils
import comfy.lora as CL
import folder_paths
from safetensors import safe_open

from npux.diffusion.lora import LoraSet

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
LDIR = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras"
LORAS = [
    (LDIR + r"\Hyper-SDXL-8steps-lora.safetensors", 0.8),
    (LDIR + r"\tsukifox_v3_step1200.safetensors", 0.8),
]
P = "model.diffusion_model."


def main():
    cfg = comfy.sd.load_checkpoint_guess_config(
        CKPT, output_vae=False, output_clip=False,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
    )
    keys = CL.model_lora_keys_unet(cfg[0].model, {})
    patches = {}
    for path, strength in LORAS:
        d = comfy.utils.load_torch_file(path, safe_load=True)
        for k, ad in CL.load_lora(d, keys, False).items():
            patches.setdefault(k, []).append((strength, ad))

    ident = lambda a: a
    rows = []
    with safe_open(CKPT, framework="pt") as f:
        stems = [k[len(P):-7] for k in f.keys() if k.startswith(P) and k.endswith(".weight")]
        ls = LoraSet(LORAS, stems)
        for k, pl in patches.items():
            # ComfyUI 的键是 `diffusion_model.<stem>.weight`，checkpoint 里多一层 `model.`
            if not k.endswith(".weight") or ("model." + k) not in f.keys():
                continue
            base = f.get_tensor("model." + k)
            w = base.clone()
            for strength, ad in pl:
                w = ad.calculate_weight(w, k, strength, 1.0, None, ident, torch.float32)
            ref = w.float()
            stem = k[len("diffusion_model."):-7]
            d = ls.delta(stem, tuple(base.shape), mode="f32")
            if d is None:
                continue
            ours = base.float() + d
            rows.append((float((ours - ref).abs().max()), k))

    rows.sort(reverse=True)
    d = [r[0] for r in rows]
    print("n=%d 最大差 中位 %.2e 90分位 %.2e 最大 %.2e" % (len(d), np.median(d), np.percentile(d, 90), max(d)))
    for v, k in rows[:5]:
        print("  %.3e %s" % (v, k))


if __name__ == "__main__":
    main()