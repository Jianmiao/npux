"""ComfyUI UNet 按层从共享 DRAM 池 staging 到 XPU 的可行性探针。

顺序很关键：先在进程里构造 DynamicUNetRuntime（NPU 驱动先初始化）、把权重池填好，
再触发 torch.xpu / 导入 ComfyUI。本探针先用 transpose=False 的池（与 ComfyUI
原始权重重排一致）验证：
  1) hook 后前向输出与原生 ComfyUI UNet 逐元素对齐；
  2) drop_weights=True 释放模块常驻权重后 XPU 显存下降；
  3) 单次前向从池 staging 的字节数/耗时。
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\Intel NPU推理后端自建")
COMFY = r"D:\ComfyUI_windows_portable_intel\ComfyUI"
CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
INDEX = str(ROOT / "artifacts" / "blobs" / "136x240_dyn" / "index.json")
OUT_JSON = ROOT / "artifacts" / "dynamic" / "results" / "comfy_pool_hooks_probe.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, COMFY)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from npux.diffusion.dyn_runtime import DynamicUNetRuntime  # noqa: E402


def main():
    t_all = time.perf_counter()
    print("[1] 构造 DynamicUNetRuntime（先于任何 torch.xpu 调用）...", flush=True)
    rt = DynamicUNetRuntime(CKPT, INDEX, loras=None, log=print,
                            load_graphs=False, transpose=False)
    rt.load(with_graphs=False)
    print(f"    pool filled in {rt.pool_fill_time:.2f}s, ptr={hex(rt.pool_ptr)}, "
          f"weights={len(rt.weight_index)}", flush=True)

    print("[2] 触发 torch.xpu 并导入 ComfyUI...", flush=True)
    xpu_ok = torch.xpu.is_available()
    print("    xpu_available=", xpu_ok,
          "device=", torch.xpu.get_device_name(0) if xpu_ok else None, flush=True)

    import comfy.sd  # noqa: E402
    import folder_paths  # noqa: E402
    import comfy.model_management as mm  # noqa: E402

    mm.unload_all_models()
    t0 = time.perf_counter()
    cfg = comfy.sd.load_checkpoint_guess_config(
        CKPT, output_vae=False, output_clip=False,
        embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model = cfg[0]
    unet = model.model.diffusion_model.eval()
    print(f"[3] ComfyUI UNet loaded in {time.perf_counter()-t0:.1f}s", flush=True)

    # 固定输入（全部在 CPU 生成后搬到 xpu，避免随机数受设备影响）
    g = torch.Generator().manual_seed(1234)
    x_cpu = (torch.randn(1, 4, 136, 240, generator=g) * 0.5).to(torch.float16)
    ctx_cpu = (torch.randn(1, 77, 2048, generator=g) * 0.5).to(torch.float16)
    y_cpu = (torch.randn(1, 2816, generator=g) * 0.5).to(torch.float16)
    t_cpu = torch.tensor([500.0], dtype=torch.float32)

    def run_unet(tag):
        x = x_cpu.to("xpu")
        ctx = ctx_cpu.to("xpu")
        y = y_cpu.to("xpu")
        t = t_cpu.to("xpu")
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = unet(x, t, context=ctx, y=y, transformer_options={})
        torch.xpu.synchronize()
        dt = time.perf_counter() - t0
        print(f"    {tag}: {dt:.2f}s out={tuple(out.shape)} {out.dtype}", flush=True)
        return out.detach().float().cpu().numpy(), dt

    # 基线前向
    print("[4] 基线（原生常驻 XPU 权重）前向...", flush=True)
    _warm_base_out, warm_base_dt = run_unet("baseline-warm")
    base_out, base_dt = run_unet("baseline")
    mem_before = torch.xpu.memory_allocated() / 1e6
    print(f"    xpu memory_allocated after baseline: {mem_before:.1f} MB", flush=True)

    # 安装池 staging 钩子并释放模块常驻权重
    from npux.dynamic.comfy_hooks import PoolWeightSource, install_pool_weights
    print("[5] 安装池 staging 钩子（释放常驻权重）...", flush=True)
    source = PoolWeightSource.from_dyn_unet(rt)
    stats = install_pool_weights(unet, source, drop_weights=True, log=print)
    controller = stats.get("controller")
    gc.collect()
    torch.xpu.empty_cache()
    torch.xpu.synchronize()
    mem_after = torch.xpu.memory_allocated() / 1e6
    print(f"    xpu memory_allocated after drop: {mem_after:.1f} MB "
          f"(delta {mem_after-mem_before:.1f} MB)", flush=True)

    # 预热一次（着色器/缓存分配器）
    print("[6] 池 staging 前向（预热）...", flush=True)
    source.reset_stats()
    if controller is not None:
        controller.reset_stats()
    warm_out, warm_dt = run_unet("pooled-warm")
    print("    warm stats:", controller.stats() if controller is not None else source.stats(), flush=True)
    # 稳态
    print("[7] 池 staging 前向（稳态）...", flush=True)
    source.reset_stats()
    if controller is not None:
        controller.reset_stats()
    pool_out, pool_dt = run_unet("pooled")
    block_stats = controller.stats() if controller is not None else None
    print("    steady stats:", block_stats if block_stats is not None else source.stats(), flush=True)

    diff = np.abs(pool_out - base_out)
    maxabs = float(diff.max())
    meanabs = float(diff.mean())
    cos = float(np.dot(pool_out.ravel(), base_out.ravel()) /
                (np.linalg.norm(pool_out.ravel()) * np.linalg.norm(base_out.ravel()) + 1e-12))
    print(f"[8] diff vs baseline: maxabs={maxabs:.6g} meanabs={meanabs:.6g} cos={cos:.8f}", flush=True)

    res = {
        "xpu_available": bool(xpu_ok),
        "xpu_device": torch.xpu.get_device_name(0) if xpu_ok else None,
        "pool_ptr": hex(rt.pool_ptr),
        "pool_fill_s": round(rt.pool_fill_time, 3),
        "baseline_warm_s": round(warm_base_dt, 3),
        "baseline_s": round(base_dt, 3),
        "pooled_warm_s": round(warm_dt, 3),
        "pooled_s": round(pool_dt, 3),
        "staging": block_stats if block_stats is not None else source.stats(),
        "leaf_stats": source.stats(),
        "xpu_mem_mb_before": round(mem_before, 1),
        "xpu_mem_mb_after_drop": round(mem_after, 1),
        "xpu_mem_saved_mb": round(mem_before - mem_after, 1),
        "diff": {"maxabs": maxabs, "meanabs": meanabs, "cos": cos},
        "hooks": {k: v for k, v in stats.items() if k not in ("skipped", "controller")},
        "skipped_count": len(stats.get("skipped", [])),
        "total_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[9] wrote {OUT_JSON}", flush=True)
    rt.close()


if __name__ == "__main__":
    main()