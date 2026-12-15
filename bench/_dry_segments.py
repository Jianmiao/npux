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

def dry(latent):
    with safe_open(CKPT, framework="pt") as f:
        m = load_sdxl_unet(f)
    pipe = S.NpuPipeline(m, latent=latent, weight_dtype="float16")
    # 只校验示例形状是否与模块自洽，不编译
    for name, mod, inames, part, ci, lvl, co, emit in pipe.segs:
        args = pipe._samples(inames, ci, lvl, co)
        try:
            with torch.no_grad(): out = mod(*args)
        except Exception as e:
            print(f"[FAIL] {name}: {e}"); return
        assert out.shape[1] == co, (name, out.shape, co)
        print(f"  {name:<10} {tuple(args[0].shape)} -> {tuple(out.shape)}")
        pipe.nets[name] = FakeNet(mod, inames)
    torch.manual_seed(0)
    x = torch.randn(1,4,latent,latent); ctx = torch.randn(1,77,2048)*0.5; y = torch.randn(1,2816); t = torch.tensor([800.0])
    with torch.no_grad():
        emb = m.encode_cond(t, y); ref = m(x, t, ctx, y).numpy()
    out = pipe.run(x.numpy(), emb.numpy(), ctx.numpy())
    d = np.abs(out - ref)
    print(f"latent {latent}: 输出 {out.shape}  最大差 {d.max():.2e}  skip 数 {len([s for s in pipe.segs if s[7]])}")

dry(8)
dry(2)

