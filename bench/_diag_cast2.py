import io, torch, onnx
import torch.nn as nn
import torch.nn.functional as F
from npuforge.diffusion.unet import load_sdxl_unet
from safetensors import safe_open
CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
with safe_open(CKPT, framework="pt") as f:
    m = load_sdxl_unet(f)

class GN2(nn.Module):
    def __init__(s, ch, g=32, eps=1e-6):
        super().__init__(); s.g, s.eps = g, eps
        s.weight = nn.Parameter(torch.ones(ch)); s.bias = nn.Parameter(torch.zeros(ch))
    def forward(s, x):
        b, c, h, w = x.shape
        y = x.reshape(b, s.g, -1)
        y = (y - y.mean(-1, keepdim=True)) / torch.sqrt(y.var(-1, keepdim=True) + s.eps)
        return y.reshape(b, c, h, w) * s.weight[None,:,None,None] + s.bias[None,:,None,None]

class R2(nn.Module):
    def __init__(s, ci, co):
        super().__init__(); s.n1 = GN2(ci); s.c1 = nn.Conv2d(ci, co, 3, padding=1)
        s.emb = nn.Linear(1280, co); s.n2 = GN2(co); s.c2 = nn.Conv2d(co, co, 3, padding=1)
        s.skip = nn.Conv2d(ci, co, 1) if ci != co else None
    def forward(s, x, emb):
        h = s.c1(F.silu(s.n1(x)))
        h = h + s.emb(F.silu(emb))[:, :, None, None]
        h = s.c2(F.silu(s.n2(h)))
        return (s.skip(x) if s.skip is not None else x) + h

r = R2(320, 320).eval()
r.load_state_dict(m.in_blocks[0].res.state_dict())
buf = io.BytesIO()
torch.onnx.export(r, (torch.zeros(1,320,8,8), torch.zeros(1,1280)), buf,
                  input_names=["x","emb"], output_names=["y"], opset_version=17, dynamo=False)
g = onnx.load_from_string(buf.getvalue())
casts = [n for n in g.graph.node if n.op_type == "Cast"]
print("Cast 数量", len(casts), [n.name for n in casts])
print("节点总数", len(g.graph.node))
