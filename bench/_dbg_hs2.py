import numpy as np, torch
from npuforge.diffusion.unet import load_sdxl_unet
from npuforge.diffusion import segments as S
from safetensors import safe_open
CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
class FakeNet:
    def __init__(s, mod, inames): s.mod, s.inames = mod, inames
    def run(s, feeds):
        args = [torch.from_numpy(np.ascontiguousarray(feeds[k])) for k in s.inames]
        with torch.no_grad(): return {"y": s.mod(*args).numpy()}
with safe_open(CKPT, framework="pt") as f:
    m = load_sdxl_unet(f)
pipe = S.NpuPipeline(m, latent=8)
for name, mod, inames, part, ci, lvl, co, emit in pipe.segs:
    pipe.nets[name] = FakeNet(mod, inames)
x = torch.randn(1,4,8,8); ctx = torch.randn(1,77,2048); y = torch.randn(1,2816)
with torch.no_grad():
    emb = m.encode_cond(torch.tensor([800.0]), y)
# 复刻 run 的收集过程
h = pipe.nets["conv_in"].run({"x": x.numpy()})["y"]
hs=[h]
for name, mod, inames, part, ci, lvl, co, emit in pipe.segs:
    if part != "head" or name == "conv_in": continue
    feeds = {"x": h, "emb": emb.numpy(), "ctx": ctx.numpy()}
    h = pipe.nets[name].run(feeds)["y"]
    if emit: hs.append(h)
print("hs:", [a.shape for a in hs])
print("skips:", [a.shape for a in reversed(hs)])
