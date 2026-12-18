"""验证 transpose=True 的共享池（NPU 实际使用的池布局）给 ComfyUI GPU 按块 staging。

步骤：
  1) 先构造 DynamicUNetRuntime(transpose=True, loras=None) 只填池；
  2) 加载 ComfyUI UNet，记录原生前向 baseline_orig（原始 240x135 latent）；
  3) 把模型的 3x3 Conv 权空间转置（与 NPU 池同口径），在转置+pad8 输入上跑 baseline_t；
  4) 安装池 staging 钩子并释放常驻权重，在同一转置输入上跑 pooled_t，需与 baseline_t 逐元素一致；
  5) 再用 wrap_unet_transposed_forward 包整个 UNet，验证从原始 latent 调用也等价，
     并量测稳态耗时 / 显存下降。
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\Intel NPU推理后端自建")
COMFY = r"D:\ComfyUI_windows_portable_intel\ComfyUI"
CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
INDEX = str(ROOT / "artifacts" / "blobs" / "136x240_dyn" / "index.json")
OUT_JSON = ROOT / "artifacts" / "dynamic" / "results" / "comfy_pool_hooks_transpose.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, COMFY)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from npux.diffusion.dyn_runtime import DynamicUNetRuntime  # noqa: E402


def main():
    t_all = time.perf_counter()
    rt = DynamicUNetRuntime(CKPT, INDEX, loras=None, log=print,
                            load_graphs=False, transpose=True)
    rt.load(with_graphs=False)
    print(f"[1] pool filled (transpose=True) in {rt.pool_fill_time:.2f}s ptr={hex(rt.pool_ptr)}", flush=True)
    assert torch.xpu.is_available(), "xpu unavailable"
    import comfy.sd  # noqa: E402
    import folder_paths  # noqa: E402
    import comfy.model_management as mm  # noqa: E402
    import torch.nn.functional as F  # noqa: E402

    mm.unload_all_models()
    cfg = comfy.sd.load_checkpoint_guess_config(
        CKPT, output_vae=False, output_clip=False,
        embedding_directory=folder_paths.get_folder_paths("embeddings"))
    unet = cfg[0].model.diffusion_model.eval()

    g = torch.Generator().manual_seed(4321)
    x_cpu = (torch.randn(1, 4, 240, 135, generator=g) * 0.5).to(torch.float16)
    ctx_cpu = (torch.randn(1, 77, 2048, generator=g) * 0.5).to(torch.float16)
    y_cpu = (torch.randn(1, 2816, generator=g) * 0.5).to(torch.float16)
    t_cpu = torch.tensor([500.0], dtype=torch.float32)

    def pad8_transpose(x):
        xt = x.transpose(-1, -2).contiguous()
        h, w = xt.shape[-2], xt.shape[-1]
        ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
        if (ph, pw) != (h, w):
            xt = F.pad(xt, (0, pw - w, 0, ph - h))
        return xt

    def run_input(x_in, tag):
        x = x_in.to("xpu")
        ctx = ctx_cpu.to("xpu")
        y = y_cpu.to("xpu")
        t = t_cpu.to("xpu")
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = unet(x, t, context=ctx, y=y, transformer_options={})
        torch.xpu.synchronize()
        dt = time.perf_counter() - t0
        print(f"    {tag}: {dt:.2f}s out={tuple(out.shape)}", flush=True)
        return out.detach().float().cpu().numpy(), dt

    print("[2] 基线 original (原始权重 + 原始输入)...", flush=True)
    base_orig, _ = run_input(x_cpu, "baseline-orig")

    # 转置模型 3x3 conv 权重，跑转置+pad8 输入
    n_tr = 0
    for m in unet.modules():
        if isinstance(m, torch.nn.Conv2d):
            w = m.weight
            if w is not None and w.ndim == 4 and tuple(w.shape[2:]) == (3, 3):
                m.weight.data = w.data.transpose(2, 3).contiguous()
                n_tr += 1
    print(f"[3] transposed {n_tr} conv3x3 weights; 基线 transposed 输入...", flush=True)
    xp_cpu = pad8_transpose(x_cpu)
    _, _ = run_input(xp_cpu, "baseline-t-warm")
    base_t, base_t_dt = run_input(xp_cpu, "baseline-t")

    # 安装池 staging 钩子
    from npux.dynamic.comfy_hooks import (
        PoolWeightSource, install_pool_weights, wrap_unet_transposed_forward)
    print("[4] install pool hooks + drop weights...", flush=True)
    source = PoolWeightSource.from_dyn_unet(rt)
    stats = install_pool_weights(unet, source, drop_weights=True, log=print)
    controller = stats["controller"]
    gc.collect()
    torch.xpu.empty_cache()
    torch.xpu.synchronize()
    mem_after = torch.xpu.memory_allocated() / 1e6
    print(f"    xpu mem allocated after drop: {mem_after:.1f} MB", flush=True)

    print("[5] pooled transposed 输入（warm）...", flush=True)
    source.reset_stats(); controller.reset_stats()
    _, _ = run_input(xp_cpu, "pooled-t-warm")
    print("[6] pooled transposed 输入（steady）...", flush=True)
    source.reset_stats(); controller.reset_stats()
    pool_t, pool_t_dt = run_input(xp_cpu, "pooled-t")
    block_stats = controller.stats()
    print("    block stats:", {k: v for k, v in block_stats.items() if k != "stage_order"}, flush=True)

    diff_pt = np.abs(pool_t - base_t)
    print(f"[7] pooled_t vs baseline_t: maxabs={diff_pt.max():.6g} meanabs={diff_pt.mean():.6g}", flush=True)

    # 用 wrapper 从原始 latent 调用（内部转置+pad、输出裁剪+转置）
    print("[8] wrap_unet_transposed_forward 从原始 latent 调用...", flush=True)
    wstats = wrap_unet_transposed_forward(unet)
    source.reset_stats(); controller.reset_stats()
    wrapped, wrapped_dt = run_input(x_cpu, "pooled-wrapped")
    block_stats_w = controller.stats()
    # 与 baseline_t 裁剪转置结果比较
    base_t_ct = base_t[:, :, :135, :240].transpose(0, 1, 3, 2)
    dw = np.abs(wrapped - base_t_ct)
    do = np.abs(wrapped - base_orig)
    print(f"    wrapped vs baseline_t_ct: maxabs={dw.max():.6g} meanabs={dw.mean():.6g}", flush=True)
    print(f"    wrapped vs baseline_orig(240x135): maxabs={do.max():.6g} meanabs={do.mean():.6g}", flush=True)

    res = {
        "pool_fill_s": round(rt.pool_fill_time, 3),
        "conv3x3_transposed": n_tr,
        "baseline_t_s": round(base_t_dt, 3),
        "pooled_t_warm_s": round(wrapped_dt, 3),
        "pooled_t_s": round(pool_t_dt, 3),
        "wrapped_s": round(wrapped_dt, 3),
        "block_stats": {k: v for k, v in block_stats.items() if k != "stage_order"},
        "block_stats_wrapped": {k: v for k, v in block_stats_w.items() if k != "stage_order"},
        "xpu_mem_mb_after_drop": round(mem_after, 1),
        "diff_pooled_vs_baseline_t": {"maxabs": float(diff_pt.max()), "meanabs": float(diff_pt.mean())},
        "diff_wrapped_vs_baseline_t_ct": {"maxabs": float(dw.max()), "meanabs": float(dw.mean())},
        "diff_wrapped_vs_baseline_orig": {"maxabs": float(do.max()), "meanabs": float(do.mean())},
        "wrapped_padded_shapes": wstats["padded_shapes"],
        "total_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[9] wrote {OUT_JSON}", flush=True)
    rt.close()


if __name__ == "__main__":
    main()