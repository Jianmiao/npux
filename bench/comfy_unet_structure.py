"""打印 ComfyUI SDXL UNet 的真实结构（通道/层数/头数），用于和库里实现逐项对齐。"""

import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")

import comfy.sd
import folder_paths
import torch
from comfy.ldm.modules.diffusionmodules import openaimodel as oa

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def desc(m, ind=0):
    p = "  " * ind
    n = type(m).__name__
    if n == "Conv2d":
        return f"Conv{tuple(m.weight.shape)} pad{m.padding}"
    if n in ("GroupNorm", "LayerNorm"):
        return f"{n}({m.num_groups if hasattr(m,'num_groups') else '-'},{m.num_channels if hasattr(m,'num_channels') else '-'},eps{m.eps:g})"
    if n == "Linear":
        return f"Lin{tuple(m.weight.shape)}"
    if n == "SiLU":
        return "SiLU"
    if n == "Dropout":
        return "Drop"
    if n == "Identity":
        return "Id"
    if n in ("Upsample", "Downsample"):
        inner = [desc(c, 0) for c in m.children()]
        return f"{n}{inner}"
    if n == "ResnetBlock":
        return f"Res({m.in_channels}->{m.out_channels})"
    if n == "SpatialTransformer":
        d = len(m.transformer_blocks)
        a = m.transformer_blocks[0].attn1
        return f"ST(depth{d},h{a.heads},dim{m.in_channels},ctx{getattr(a, "context_dim", "-")})"
    if n == "BasicTransformerBlock":
        a1 = m.attn1
        return f"TB(d{a1.heads}*{a1.dim_head},ctx{a1.context_dim})"
    if n == "CrossAttention":
        return f"CA(h{m.heads},d{m.dim_head},ctx{getattr(m, "context_dim", "-")})"
    if n in ("GEGLU", "FeedForward"):
        return n + "(" + ",".join(desc(c, 0) for c in m.children() if len(list(c.parameters())) or True) + ")"
    return n


def main():
    cfg = comfy.sd.load_checkpoint_guess_config(CKPT, output_vae=False, output_clip=False,
                                                embedding_directory=folder_paths.get_folder_paths("embeddings"))
    unet = cfg[0].model.diffusion_model
    g = lambda n: getattr(unet, n, "-")
    print("model_channels", g("model_channels"), "out_ch", g("out_channels"),
          "num_res_blocks", g("num_res_blocks"), "channel_mult", g("channel_mult"),
          "ctx_dim", g("context_dim"), "adm_in", g("adm_in_channels"),
          "use_linear_projection", g("use_linear_projection"))

    def dump(tag, seq):
        for i, blk in enumerate(seq):
            print(f"{tag}[{i}] {type(blk).__name__} ({len(blk)} layers)")
            for j, c in enumerate(blk):
                print(f"    {j:<2} {desc(c)}")

    dump("in", unet.input_blocks)
    print(f"mid {type(unet.middle_block).__name__} ({len(unet.middle_block)})")
    for j, c in enumerate(unet.middle_block):
        print(f"    {j:<2} {desc(c)}")
    dump("out", unet.output_blocks)
    print("out head:", [desc(c) for c in unet.out])


if __name__ == "__main__":
    main()