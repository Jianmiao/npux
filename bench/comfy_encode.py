"""用 ComfyUI 的 CLIP 编出真实条件，base64(npz) 打到 stdout，供项目 venv 那边喂 NPU。

为什么必须跨进程：项目 venv 没有 torch-xpu，ComfyUI 的 python 没有 onnx，
两边都不能替对方干活。数组不进磁盘，直接走 stdout/stdin。

  D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe -s bench\\comfy_encode.py --prompt "..." --neg "..."
"""

import argparse
import base64
import io
import json
import sys

sys.path.insert(0, r"D:\ComfyUI_windows_portable_intel\ComfyUI")

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="1girl, fox ears, purple eyes, white dress, masterpiece, best quality")
    ap.add_argument("--neg", default="lowres, bad anatomy, worst quality")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--lora", default="")
    ap.add_argument("--lora-weight", type=float, default=0.8)
    ap.add_argument("--height", type=int, default=1088)
    ap.add_argument("--width", type=int, default=1920)
    args = ap.parse_args()

    import numpy as np
    import torch
    import comfy.sd
    import folder_paths

    out = comfy.sd.load_checkpoint_guess_config(
        args.ckpt, output_vae=False, output_clip=True,
        embedding_directory=folder_paths.get_folder_paths("embeddings"))
    clip = out[1]

    if args.lora:
        import comfy.utils
        lora = comfy.utils.load_torch_file(args.lora, safe_load=True)
        clip, _ = comfy.sd.load_lora_for_models(out[0], clip, lora, args.lora_weight, 0)

    # SDXL 的 adm=y 是 cat([pooled 1280, 6 个标量的 256 维正弦嵌入 1536]) = 2816，
    # 跟 ComfyUI 的 SDXL.encode_adm 必须完全一致，否则 label_emb 那一支全错
    from comfy.model_base import Timestep
    embedder = Timestep(256)

    def make_y(pooled):
        vals = [args.height, args.width, 0.0, 0.0, args.height, args.width]
        flat = torch.flatten(torch.cat([embedder(torch.Tensor([v])) for v in vals]))
        flat = flat.unsqueeze(0).repeat(pooled.shape[0], 1)
        return torch.cat([pooled, flat], dim=1)

    def enc(text):
        toks = clip.tokenize(text)
        cond_t, extra = clip.encode_from_tokens_scheduled(toks)[0]
        return cond_t, make_y(extra["pooled_output"])

    (c_t, c_y), (u_t, u_y) = enc(args.prompt), enc(args.neg)
    print(f"cross {tuple(c_t.shape)} pooled {tuple(c_y.shape)}", file=sys.stderr)
    print(f"absmax cross {c_t.abs().max():.3f} pooled {c_y.abs().max():.3f}",
          file=sys.stderr)

    buf = io.BytesIO()
    np.savez(buf,
             ctx_cond=c_t.float().cpu().numpy(),
             y_cond=c_y.float().cpu().numpy(),
             ctx_uncond=u_t.float().cpu().numpy(),
             y_uncond=u_y.float().cpu().numpy())
    print(base64.b64encode(buf.getvalue()).decode())
    print(json.dumps({"ok": True}), file=sys.stderr)


if __name__ == "__main__":
    main()