"""全量审计：把「我们合并的 LoRA」和「ComfyUI patch 后的权重」逐个权重比。

跑在 ComfyUI 的 python 里（它有 xpu 与 comfy），但直接 import 项目里的 LoraSet（纯 torch + safetensors）。
"""

import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")
sys.path.insert(0, r"E:\Intel NPU推理后端自建")

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
L = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras"
LORAS = [(L + r"\Hyper-SDXL-8steps-lora.safetensors", 0.8),
         (L + r"\tsukifox_v3_step1200.safetensors", 0.8)]
PREFIX = "model.diffusion_model."


def main():
    import numpy as np
    import torch
    import comfy.sd
    import comfy.utils
    import folder_paths
    from safetensors import safe_open

    from npux.diffusion.lora import LoraSet

    cfg = comfy.sd.load_checkpoint_guess_config(CKPT, output_vae=False, output_clip=False,
                                                embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model = cfg[0]
    for path, s in LORAS:
        model, _ = comfy.sd.load_lora_for_models(model, None, comfy.utils.load_torch_file(path, safe_load=True), s, 0.0)
    patched = model.model.diffusion_model.state_dict()

    stats = []
    with safe_open(CKPT, framework="pt") as f:
        stems = [k[len(PREFIX):-len(".weight")] for k in f.keys()
                 if k.startswith(PREFIX) and k.endswith(".weight")]
        ls = LoraSet(LORAS, stems)
        print(f"LoraSet 命中 {len(ls)}")
        n_hit = n_zero = 0
        for k, v in patched.items():
            if not k.endswith(".weight"):
                continue
            key = PREFIX + k
            if key not in f.keys():
                continue
            base = f.get_tensor(key).float()
            ref = v.float().cpu()
            d = ls.delta(k[:-len(".weight")], tuple(base.shape))
            if d is None:
                n_zero += 1
                ours = base
            else:
                n_hit += 1
                ours = base + d
            diff = (ours - ref).abs().max().item()
            scale = max(ref.abs().max().item(), 1e-9)
            stats.append((diff, diff / scale, k, bool(d is not None)))

    stats.sort(reverse=True)
    print(f"有增量 {n_hit} 个，无增量 {n_zero} 个")
    print("绝对差最大的 8 个：")
    for diff, rel, k, has in stats[:8]:
        print(f"  {k:<62} {'有' if has else '无'} 绝对 {diff:.3e} 相对 {rel:.3e}")
    arr = np.array([s[0] for s in stats])
    print(f"绝对差 中位 {np.median(arr):.3e} 90分位 {np.percentile(arr, 90):.3e} 最大 {arr.max():.3e}")


if __name__ == "__main__":
    main()