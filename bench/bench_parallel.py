"""NPU / GPU 能否真并发：两进程各跑一侧，比较单独与重叠时的墙钟。

同一份 level 权重，两边各跑一遍。
  NPU 侧（要 onnx，用项目 venv）：
    .venv\\Scripts\\python.exe bench\\bench_parallel.py --side npu  --iters 15 --size 64
  GPU 侧（要 xpu，用 ComfyUI 的 python）：
    D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe bench\\bench_parallel.py --side gpu --iters 15 --size 64 --dtype bf16

并发跑：两个进程都带同一个 --start-at <unix 秒>，各自做完 warmup 就空转到那一秒再开跑，
这样不需要任何 IPC，也不会互相等。

判读：
    concurrent ≈ max(单侧)   -> 真并行
    concurrent ≈ 两侧之和    -> 驱动层把两个设备串起来了，并行是假的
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
sys.path.insert(0, str(ROOT / "bench"))

import probe_unet_level as P  # noqa: E402

DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}


def _inputs(size, ch_in, dev, dtype):
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(1, ch_in, size, size, generator=g).to(dev, dtype)
    emb = (torch.randn(1, 1280, generator=g) * 2).to(dev, dtype)
    ctx = (torch.randn(1, 77, 2048, generator=g) * 0.5).to(dev, dtype)
    return x, emb, ctx


def _wait_until(t):
    if t is None:
        return
    d = t - time.time()
    if d > 0:
        time.sleep(d)


def run_npu(args):
    with safe_open(P.CKPT, framework="pt") as f:
        m = P.load_level(f, args.level, args.ch_in, args.ch, args.heads, args.layers, not args.no_down)
    x, emb, ctx = _inputs(args.size, args.ch_in, "cpu", torch.float32)

    buf = io.BytesIO()
    torch.onnx.export(m, (x, emb, ctx), buf, input_names=["x", "emb", "ctx"],
                      output_names=["y"], opset_version=17, do_constant_folding=True,
                      dynamo=False)

    import onnx
    from npuforge.backends.npu import NpuBackend
    from npuforge.frontend.onnx_frontend import OnnxFrontend

    graph = OnnxFrontend().load_proto(onnx.load_from_string(buf.getvalue()), name="par")
    be = NpuBackend()
    if not be.available():
        print("NPU 不可用")
        return 1
    t0 = time.perf_counter()
    comp = be.compile(graph)
    print(f"[npu] 编译 {time.perf_counter() - t0:.1f}s", flush=True)

    feeds = {"x": x.numpy(), "emb": emb.numpy(), "ctx": ctx.numpy()}
    for _ in range(3):
        comp.run(feeds)

    _wait_until(args.start_at)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        comp.run(feeds)
    total = time.perf_counter() - t0
    comp.close()
    print(f"RESULT side=npu iters={args.iters} per_ms={total / args.iters * 1000:.1f} total_ms={total * 1000:.0f}"
          f" start={t0:.3f} end={time.time():.3f}", flush=True)
    return 0


def run_gpu(args):
    dev = "xpu" if torch.xpu.is_available() else "cpu"
    dt = DTYPES[args.dtype]
    with safe_open(P.CKPT, framework="pt") as f:
        m = P.load_level(f, args.level, args.ch_in, args.ch, args.heads, args.layers,
                         not args.no_down).to(dev).to(dt).eval()
    x, emb, ctx = _inputs(args.size, args.ch_in, dev, dt)

    with torch.no_grad():
        for _ in range(3):
            m(x, emb, ctx)
        if dev == "xpu":
            torch.xpu.synchronize()

    _wait_until(args.start_at)
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(args.iters):
            m(x, emb, ctx)
        if dev == "xpu":
            torch.xpu.synchronize()
        total = time.perf_counter() - t0
    print(f"RESULT side=gpu iters={args.iters} per_ms={total / args.iters * 1000:.1f} total_ms={total * 1000:.0f}"
          f" start={t0:.3f} end={time.time():.3f} dtype={args.dtype} dev={dev}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["npu", "gpu"], required=True)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--ch-in", type=int, default=320)
    ap.add_argument("--ch", type=int, default=640)
    ap.add_argument("--heads", type=int, default=10)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--no-down", action="store_true")
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--start-at", type=float, default=None)
    args = ap.parse_args()
    return run_npu(args) if args.side == "npu" else run_gpu(args)


if __name__ == "__main__":
    raise SystemExit(main())