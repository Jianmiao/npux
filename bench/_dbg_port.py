import numpy as np, torch
from safetensors import safe_open
from npuforge.diffusion import seg_compile as SC
from npuforge.diffusion.segments import compile_segment
from npuforge import zero
CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
with safe_open(CKPT, framework="pt") as f:
    segs = SC.scan(f)
    seg = [s for s in segs if s[0] == "out3"][0]
    mod, inames = SC.build(f, seg)
samples = SC.make_samples(inames, seg, 8)
print("inames", inames, "samples", [tuple(t.shape) for t in samples])
blob, _ = compile_segment(mod, inames, samples, "float16")
net = zero.Runtime().load(blob)
print("blob inputs:", [(a.name, a.shape) for a in net.inputs])
print("blob outputs:", [(a.name, a.shape) for a in net.outputs])
# 与 torch 对拍一次
with torch.no_grad():
    ref = mod(*samples).numpy()
out = next(iter(net.run({inames[i]: samples[i].numpy() for i in range(len(inames))}).values()))
print("shape", out.shape, "最大差", np.abs(out-ref).max())
