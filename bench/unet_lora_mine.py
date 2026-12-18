"""torch f32 + LoRA（我们自己合并）对 ComfyUI 的 golden，用来看差异到底出在 LoRA 语义还是 NPU 编译。"""

import base64
import io
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from npux.diffusion.lora import LoraSet  # noqa: E402
from npux.diffusion.unet import load_sdxl_unet  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
L = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras"
LORAS = [(L + r"\Hyper-SDXL-8steps-lora.safetensors", 0.8),
         (L + r"\tsukifox_v3_step1200.safetensors", 0.8)]
PREFIX = "model.diffusion_model."


def main():
    z = np.load(io.BytesIO(base64.b64decode(sys.stdin.read().strip())))
    x, ctx, y, ref = (torch.from_numpy(z["x"]).float(), torch.from_numpy(z["ctx"]).float(),
                      torch.from_numpy(z["y"]).float(), z["out"].astype(np.float32))

    with safe_open(CKPT, framework="pt") as f:
        m = load_sdxl_unet(f).float()
        stems = [k[len(PREFIX):-len(".weight")] for k in f.keys()
                 if k.startswith(PREFIX) and k.endswith(".weight")]
        ls = LoraSet(LORAS, stems)
        hit = 0
        with torch.no_grad():
            for name, p in m.named_parameters():
                if not name.endswith(".weight"):
                    continue
                stem = ".".join(k for k in name.split(".") if k != "weight")
                d = ls.delta(stem, tuple(p.shape))
                if d is not None:
                    p.add_(d)
                    hit += 1
        print(f"合并进 {hit} 个权重")

        out = m(x, torch.tensor([800.0]), ctx, y).detach().numpy()

    d = np.abs(out - ref)
    print(f"torch+Lora 输出 max {np.abs(out).max():.3f}  对 golden 最大差 {d.max():.4e} "
          f"相对 {d.max()/max(float(np.abs(ref).max()),1e-9):.3e} 平均 {d.mean():.4e}")


if __name__ == "__main__":
    main()