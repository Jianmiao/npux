import io, torch, onnx, numpy as np
from npuforge.diffusion.unet import load_sdxl_unet
from safetensors import safe_open
import torch.nn as nn
CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
with safe_open(CKPT, framework="pt") as f:
    m = load_sdxl_unet(f)
class W(nn.Module):
    def __init__(s, r): super().__init__(); s.r = r
    def forward(s, x, emb): return s.r(x, emb)
w = W(m.in_blocks[0].res).eval()
buf = io.BytesIO()
torch.onnx.export(w, (torch.zeros(1,320,8,8), torch.zeros(1,1280)), buf,
                  input_names=["x","emb"], output_names=["y"], opset_version=17, dynamo=False)
g = onnx.load_from_string(buf.getvalue())
init = {t.name: t for t in g.graph.initializer}
cons = {}
for n in g.graph.node:
    for i in n.input: cons.setdefault(i, []).append((n.op_type, n.name))
casts = [n for n in g.graph.node if n.op_type == "Cast"]
print("Cast 数量", len(casts))
for n in casts[:12]:
    to = [a.i for a in n.attribute if a.name == "to"][0]
    src = n.input[0]
    src_kind = "init" if src in init else "act"
    print(f"  {n.name} to={to} from={src_kind} {src} -> 消费 {cons.get(n.output[0])}")
