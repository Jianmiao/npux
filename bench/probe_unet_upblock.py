"""把 up 路径的第一个块（2560→1280 + 10 层 transformer + skip 拼接）送上 NPU。

这是整条 up 路径里最重的一块，也是形状最容易错的一块：
torch.cat([h, skip], 1) 的通道顺序（先主路后 skip）必须和 checkpoint 训练时一致，
错了不会报形状错，只会让图糊掉——所以必须靠对拍数字确认。
"""

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npuforge.diffusion.unet import CTX_DIM, UpBlock, _load_res, _load_tr  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
PREFIX = "model.diffusion_model."


class Tail0(torch.nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, h, skip, emb, ctx):
        return self.blk(h, emb, ctx, skip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=0, help="output_blocks 序号")
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--mode", default="prenorm", choices=["prenorm", "div"])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    specs = [(2560, 1280, 20, 10, True), (1280, 640, 10, 2, False)]
    ci, co, heads, layers, up = specs[0 if args.idx == 0 else 1]
    blk = UpBlock(ci, co, heads, layers, upsample=up, mode=args.mode)
    with safe_open(CKPT, framework="pt") as f:
        def g(n):
            return f.get_tensor(PREFIX + n).float()
        pre = f"output_blocks.{args.idx}."
        _load_res(blk.res, g, pre + "0.")
        _load_tr(blk.tr, g, pre + "1.")
    net = Tail0(blk).eval()

    torch.manual_seed(0)
    h = torch.randn(1, co, args.size, args.size)
    skip = torch.randn(1, ci - co, args.size, args.size)
    emb = torch.randn(1, 1280) * 2
    ctx = torch.randn(1, 77, CTX_DIM) * 0.5

    with torch.no_grad():
        ref = net(h, skip, emb, ctx)
    print(f"torch 输出 {tuple(ref.shape)}  absmax {float(ref.abs().max()):.3f}")

    buf = io.BytesIO()
    t0 = time.perf_counter()
    torch.onnx.export(net, (h, skip, emb, ctx), buf, input_names=["h", "skip", "emb", "ctx"],
                      output_names=["y"], opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"ONNX {len(buf.getvalue()) / 1024 / 1024:.0f} MB  导出 {time.perf_counter() - t0:.1f}s（内存内）")

    import onnx
    from npuforge.backends.npu import NpuBackend
    from npuforge.frontend.onnx_frontend import OnnxFrontend

    graph = OnnxFrontend().load_proto(onnx.load_from_string(buf.getvalue()), name=f"up{args.idx}")
    print(f"IR 节点 {len(graph.ops)}")
    be = NpuBackend()
    if not be.available():
        print("NPU 不可用")
        return
    t0 = time.perf_counter()
    comp = be.compile(graph)
    print(f"编译 {time.perf_counter() - t0:.1f}s")

    feeds = {"h": h.numpy(), "skip": skip.numpy(), "emb": emb.numpy(), "ctx": ctx.numpy()}
    comp.run(feeds)
    t0 = time.perf_counter()
    for _ in range(3):
        out = comp.run(feeds)
    ms = (time.perf_counter() - t0) / 3 * 1000
    y = torch.from_numpy(np.asarray(out["y"])).float()
    d = (y - ref).abs()
    print(f"NPU {tuple(y.shape)} absmax {float(y.abs().max()):.3f}  最大误差 {float(d.max()):.4e} "
          f"相对 {float(d.max()) / float(ref.abs().max()):.3e}  {ms:.1f} ms")
    comp.close()


if __name__ == "__main__":
    main()