"""把真实 SDXL ResBlock 送进自研 NPU 后端：ONNX 全程在内存里，不落盘。

    python bench/probe_unet_npu.py --block 1 --ch 320 --size 64

流程：checkpoint 取权重 → 构造 nn.Module → torch.onnx.export 到 BytesIO
     → OnnxFrontend.load_proto（吃 ModelProto）→ NpuBackend.compile → 跑 → 对拍。
"""
import argparse
import io
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "E:/Intel NPU推理后端自建")


CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
PREFIX = "model.diffusion_model."


class ResBlock(nn.Module):
    """照 checkpoint 的真实参数摆：GN → SiLU → Conv，加时间嵌入，残差。"""

    def __init__(self, ch_in, ch_out, emb_dim=1280, groups=32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, ch_in, eps=1e-5)
        self.conv1 = nn.Conv2d(ch_in, ch_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, ch_out)
        self.norm2 = nn.GroupNorm(groups, ch_out, eps=1e-5)
        self.conv2 = nn.Conv2d(ch_out, ch_out, 3, padding=1)
        self.skip = (nn.Conv2d(ch_in, ch_out, 1) if ch_in != ch_out else None)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        if self.skip is not None:
            x = self.skip(x)
        return x + h


def load_block(block: int, ch_in: int, ch_out: int) -> ResBlock:
    m = ResBlock(ch_in, ch_out)
    p = f"input_blocks.{block}.0."
    with safe_open(CKPT, framework="pt") as f:
        def g(name):
            return f.get_tensor(PREFIX + p + name).float()

        m.norm1.weight.data, m.norm1.bias.data = g("in_layers.0.weight"), g("in_layers.0.bias")
        m.conv1.weight.data, m.conv1.bias.data = g("in_layers.2.weight"), g("in_layers.2.bias")
        m.emb.weight.data, m.emb.bias.data = g("emb_layers.1.weight"), g("emb_layers.1.bias")
        m.norm2.weight.data, m.norm2.bias.data = g("out_layers.0.weight"), g("out_layers.0.bias")
        oi = 3 if f"{PREFIX}{p}out_layers.3.weight" in f.keys() else 2
        m.conv2.weight.data = g(f"out_layers.{oi}.weight")
        m.conv2.bias.data = g(f"out_layers.{oi}.bias")
        if m.skip is not None:
            m.skip.weight.data = g("skip_connection.weight")
            m.skip.bias.data = g("skip_connection.bias")
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--ch-in", type=int, default=320)
    ap.add_argument("--ch-out", type=int, default=320)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args()

    dev = args.device if (args.device != "xpu" or torch.xpu.is_available()) else "cpu"
    from npuforge.backends.npu import NpuBackend
    from npuforge.frontend.onnx_frontend import OnnxFrontend
    m = load_block(args.block, args.ch_in, args.ch_out).to(dev)
    torch.manual_seed(0)
    x = torch.randn(1, args.ch_in, args.size, args.size, device=dev)
    emb = torch.randn(1, 1280, device=dev) * 2.0

    with torch.no_grad():
        ref = m(x, emb)
    print(f"torch 输出 {tuple(ref.shape)} absmax {float(ref.abs().max()):.3f}")

    # --- ONNX 只进内存 ---
    buf = io.BytesIO()
    t0 = time.perf_counter()
    torch.onnx.export(
        m, (x, emb), buf,
        input_names=["x", "emb"], output_names=["y"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    onnx_bytes = buf.getvalue()
    print(f"ONNX 导出 {len(onnx_bytes)/1024/1024:.1f} MB  耗时 {time.perf_counter()-t0:.2f}s（内存内，未落盘）")

    import onnx
    model = onnx.load_from_string(onnx_bytes)
    graph = OnnxFrontend().load_proto(model, name="resblock")
    ops = Counter(o.type for o in graph.ops)
    print(f"IR 节点 {len(graph.ops)} 个：{dict(ops)}")

    # --- 送 NPU ---
    be = NpuBackend()
    if not be.available():
        print("NPU 后端不可用")
        return
    t0 = time.perf_counter()
    comp = be.compile(graph)
    t_compile = time.perf_counter() - t0
    print(f"编译完成 {t_compile:.1f}s")

    feeds = {"x": x.detach().cpu().numpy().astype(np.float32),
             "emb": emb.detach().cpu().numpy().astype(np.float32)}
    comp.run(feeds)
    t0 = time.perf_counter()
    for _ in range(5):
        out = comp.run(feeds)
    t_run = (time.perf_counter() - t0) / 5
    y = torch.from_numpy(np.asarray(out["y"])).to(dev).float()
    d = (y - ref).abs()
    rel = float(d.max() / ref.abs().max())
    print(f"NPU 输出 {tuple(y.shape)} absmax {float(y.abs().max()):.3f}  "
          f"最大绝对误差 {float(d.max()):.4e}  相对 {rel:.3e}  单次 {t_run*1000:.1f} ms")
    if dev == "xpu":
        with torch.no_grad():
            for _ in range(3):
                m(x, emb)
            torch.xpu.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                m(x, emb)
            torch.xpu.synchronize()
            print(f"torch/GPU 同形状 {((time.perf_counter()-t0)/10)*1000:.1f} ms")
    comp.close()


if __name__ == "__main__":
    main()



