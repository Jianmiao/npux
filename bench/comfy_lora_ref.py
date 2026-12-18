"""校验我们的 LoRA 合并与 ComfyUI 的 patch 结果逐位一致。

ComfyUI 侧（真值）：  ...\\python_embeded\\python.exe -s bench\\comfy_lora_ref.py
项目侧：              ... | .venv\\Scripts\\python.exe bench\\lora_check.py
"""

import argparse
import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
LORAS = [
    (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors", 0.8),
    (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors", 0.8),
]
PROBES = [
    "input_blocks.4.0.in_layers.2.weight",
    "input_blocks.4.1.proj_in.weight",
    "input_blocks.7.1.transformer_blocks.0.attn1.to_q.weight",
    "output_blocks.2.1.transformer_blocks.3.attn2.to_out.0.weight",
    "middle_block.1.transformer_blocks.5.ff.net.0.proj.weight",
    "input_blocks.0.0.weight",           # conv_in，LoRA 一般只动 res 的 conv（拿来当“无增量”对照）
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="")
    args = ap.parse_args()

    import base64
    import io

    import numpy as np
    import torch
    import comfy.sd
    import comfy.utils
    import folder_paths

    cfg = comfy.sd.load_checkpoint_guess_config(CKPT, output_vae=False, output_clip=False,
                                                embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model = cfg[0]
    for path, s in LORAS:
        lora = comfy.utils.load_torch_file(path, safe_load=True)
        model, _ = comfy.sd.load_lora_for_models(model, None, lora, s, 0.0)

    unet = model.model.diffusion_model
    out = {}
    for k in PROBES:
        mod = unet
        parts = k.split(".")
        parts = parts[:-1]
        for p in parts:
            mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
        out[k] = mod.weight.detach().float().cpu().numpy()

    buf = io.BytesIO()
    np.savez(buf, **out)
    print(base64.b64encode(buf.getvalue()).decode())


if __name__ == "__main__":
    main()