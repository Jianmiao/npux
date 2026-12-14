"""把注意力拆成三个算子单独送上 NPU，判断 1.48e-2 是"表示精度"还是"累加精度"。

三个 case，都是 64×64 真实工作点下的规模：
    gemm    x(1,4096,640) @ W(640,640)      —— q/k/v 投影、proj_out 的比例
    softmax (1,4096) 行内归一              —— 长行 exp/求和
    pv      p(1,4096) @ V(4096,64)         —— 加权求和，4096 项累加

每个 case 给三个数：
    ref32      float32 参考
    ideal_f16  输入舍成 f16、用 float32 累加、结果再舍 f16   —— "f16 表示 + f32 累加"的理想实现
    npu        真机输出
npu 贴近 ideal_f16 -> vpux 是 f32 累加，误差纯来自表示，链条放大是主因
npu 明显差于 ideal_f16 -> vpux 用 f16 累加，得靠分块把累加长度压短
"""

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Gemm(nn.Module):
    def __init__(self, k, n):
        super().__init__()
        self.w = nn.Parameter(torch.randn(k, n) * 0.05)

    def forward(self, x):
        return F.linear(x, self.w)


class Softmax(nn.Module):
    def forward(self, x):
        return torch.softmax(x, dim=-1)


class PV(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.v = nn.Parameter(torch.randn(n, 64) * 0.2)

    def forward(self, p):
        return p @ self.v


def build(name, seq, k=640):
    if name == "gemm":
        return Gemm(k, k), (torch.randn(1, seq, k),)
    if name == "softmax":
        return Softmax(), (torch.randn(1, seq) * 3.0,)
    if name == "pv":
        return PV(seq), (torch.softmax(torch.randn(1, seq) * 3.0, dim=-1),)
    raise ValueError(name)


def ideal_f16(fn, args):
    """输入舍 f16 → float32 计算 → 结果舍 f16。"""
    a16 = [a.numpy().astype(np.float16).astype(np.float32) for a in args]
    with torch.no_grad():
        out = fn(*[torch.from_numpy(a) for a in a16]).numpy()
    return out.astype(np.float16).astype(np.float32)


def run_case(name, seq, iters=3):
    m, args = build(name, seq)
    m.eval()
    with torch.no_grad():
        ref = m(*args).numpy().astype(np.float32)
    ide = ideal_f16(m, args)

    buf = io.BytesIO()
    names = [f"i{i}" for i in range(len(args))]
    torch.onnx.export(m, args, buf, input_names=names, output_names=["y"],
                      opset_version=17, do_constant_folding=True, dynamo=False)

    import onnx
    from npuforge.backends.npu import NpuBackend
    from npuforge.frontend.onnx_frontend import OnnxFrontend

    graph = OnnxFrontend().load_proto(onnx.load_from_string(buf.getvalue()), name=name)
    be = NpuBackend()
    t0 = time.perf_counter()
    comp = be.compile(graph)
    ct = time.perf_counter() - t0

    feeds = {nm: a.numpy() for nm, a in zip(names, args)}
    out = np.asarray(comp.run(feeds)["y"], dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(iters):
        comp.run(feeds)
    ms = (time.perf_counter() - t0) / iters * 1000
    comp.close()

    scale = float(np.abs(ref).max()) or 1.0
    print(f"{name:<8} seq={seq:<5} IR={len(graph.ops):<4} 编译 {ct:5.1f}s  {ms:6.1f} ms  "
          f"absmax {scale:8.3f}  "
          f"npu-vs-f32 {np.abs(out - ref).max() / scale:8.2e}  "
          f"npu-vs-ideal {np.abs(out - ide).max() / scale:8.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="512,1024,4096")
    args = ap.parse_args()
    for seq in (int(s) for s in args.seqs.split(",")):
        for name in ("gemm", "softmax", "pv"):
            run_case(name, seq)


if __name__ == "__main__":
    main()