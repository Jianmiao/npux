"""GPU 侧从 DRAM 原始权重池分块 staging 到 XPU scratch 的实测探针。

用 ComfyUI 的 python_embeded（torch XPU）运行；不依赖 NPU 驱动。
- 模拟共享 DRAM 池：weights.bin mmap 成可写字节视图，按 manifest 偏移切出权重视图；
- 用 torch.from_numpy(view) 零拷贝取 CPU 视图，再分块 copy_ 到常驻 XPU scratch；
- 校验 staging 后数值逐元素相等，并用 stage 出来的权重跑一次 F.conv2d 验证 GPU 可用；
- 用大块合成权重测 CPU DRAM -> XPU 的 staging 带宽，推算 5GB SDXL 权重一遍的耗时。
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"E:\Intel NPU推理后端自建\artifacts\dynamic\mobilenetv2\manifest.json")
    ap.add_argument("--bench-mb", type=float, default=512.0, help="合成权重大小（MB），重复次数覆盖 5GB")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    manifest_path = os.path.abspath(args.manifest)
    base = os.path.dirname(manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    pool_path = os.path.join(base, m.get("pool", "weights.bin"))
    pool_bytes = int(m["pool_bytes"])
    work = m["segments"][0]
    assert torch.xpu.is_available(), "torch.xpu 不可用"
    dev = "xpu:0"
    print(f"torch={torch.__version__} device={torch.xpu.get_device_name(0)}", flush=True)

    fd = os.open(pool_path, os.O_RDWR)
    mm = mmap.mmap(fd, pool_bytes, access=mmap.ACCESS_WRITE)
    raw_u8 = np.frombuffer(mm, dtype=np.uint8)

    # 取最大权重做 staging + 数值校验（池是 f16）。
    weights = sorted(work["weights"], key=lambda w: -w["nbytes"])
    results = {"model": m["name"], "pool_bytes": pool_bytes, "weights": []}
    for w in weights[:2]:
        shape = tuple(int(x) for x in w["shape"])
        off, n = int(w["offset"]), int(w["nbytes"])
        view = raw_u8[off:off + n].view(np.float16).reshape(shape)
        n_elems = int(view.size)
        t0 = time.perf_counter()
        # CPU 视图零拷贝 -> XPU（新分配一块张量；真实加载器可换成常驻 scratch copy_）。
        t_cpu = torch.from_numpy(view)
        t_xpu = t_cpu.to(dev, non_blocking=False)
        torch.xpu.synchronize()
        dt = time.perf_counter() - t0
        # 校验逐元素相等
        back = t_xpu.cpu().numpy()
        exact = bool(np.array_equal(back, view))
        gbps = n / dt / 1e9 if dt > 0 else 0.0
        print(f"weight {w['name']} {shape} {n/1e6:.2f}MB: {dt*1e3:.2f}ms exact={exact} {gbps:.2f}GB/s", flush=True)
        results["weights"].append({
            "name": w["name"], "shape": list(shape), "nbytes": n,
            "stage_s": dt, "exact": exact, "gbps": gbps,
        })

    # 用 staging 到 XPU 的 4D 卷积权重跑一次 F.conv2d，并与 CPU torch 结果对拍。
    conv_w = next((w for w in work["weights"] if len(w["shape"]) == 4), None)
    if conv_w is not None:
        shape = tuple(int(x) for x in conv_w["shape"])
        off, n = int(conv_w["offset"]), int(conv_w["nbytes"])
        wv = raw_u8[off:off + n].view(np.float16).reshape(shape)
        w_cpu = torch.from_numpy(wv).float()
        w_xpu = torch.from_numpy(wv).to(dev)
        x = torch.randn(1, shape[1], 16, 16, dtype=torch.float16)
        y_xpu = F.conv2d(x.to(dev), w_xpu, padding=1).cpu().float()
        y_cpu = F.conv2d(x, w_xpu.cpu(), padding=1).float()
        diff = (y_xpu - y_cpu).abs().max().item()
        results["conv_check"] = {
            "weight": conv_w["name"], "shape": list(shape),
            "max_abs_vs_cpu": diff, "ok": bool(diff <= 0.05),
        }
        print(f"conv check {conv_w['name']} {shape}: max_abs={diff:.5g}", flush=True)
        del w_xpu, x, y_xpu, y_cpu

    # 分块 staging 带宽：常驻 XPU scratch（默认 32MB 一块，模拟按层/块搬运）。
    budget_bytes = int(args.bench_mb * 1024 * 1024)
    chunk_bytes = 32 * 1024 * 1024
    n_chunks = max(1, budget_bytes // chunk_bytes)
    src = np.ones(budget_bytes // 2, dtype=np.float16)
    dst = torch.empty(budget_bytes // 2, dtype=torch.float16, device=dev)
    # warmup
    dst[: chunk_bytes // 2].copy_(torch.from_numpy(src[: chunk_bytes // 2]), non_blocking=False)
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    for i in range(n_chunks):
        off = (i * (chunk_bytes // 2)) % (src.size - chunk_bytes // 2 + 1)
        dst[: chunk_bytes // 2].copy_(torch.from_numpy(src[off:off + chunk_bytes // 2]),
                                     non_blocking=False)
    torch.xpu.synchronize()
    dt = time.perf_counter() - t0
    total_bytes = n_chunks * chunk_bytes
    gbps = total_bytes / dt / 1e9
    # 把 5GB 原始权重搬一遍的估算
    est_5gb = 5.0 * 1024 ** 3 / (gbps * 1e9) if gbps > 0 else None
    print(f"staging {total_bytes/1e6:.1f}MB in {dt:.3f}s = {gbps:.2f} GB/s; 5GB pass ≈ {est_5gb:.2f}s", flush=True)
    results["staging"] = {
        "chunk_bytes": chunk_bytes, "total_bytes": total_bytes, "elapsed_s": dt,
        "gbps": gbps, "est_5gb_s": est_5gb,
    }
    del dst
    try:
        del raw_u8, view, wv
    except UnboundLocalError:
        pass
    raw_u8 = None
    view = None
    wv = None
    import gc
    gc.collect()
    try:
        mm.close()
    except BufferError:
        pass
    os.close(fd)

    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()