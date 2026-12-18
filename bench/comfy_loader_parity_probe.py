"""验证 meta 设备池加载器与常规 ComfyUI 加载器（加载后挂池钩子）数值完全一致。

流程（必须先在 torch.xpu 之前构造 NPU 运行时）：
  1) DynamicUNetRuntime(load_graphs=False) 填池（与并行采样同一份 LoRA/transpose=True 池）；
  2) 常规 load_checkpoint_guess_config + 池 hooks → GPU 负向分支输出 out_norm；
  3) 卸载、GC；改用 comfy_loader.load_sdxl_unet_from_pool（meta 结构 + 只读 8 个小参数）
     → GPU 负向分支输出 out_meta，并再跑一次 out_meta2；
  4) 比较 maxabs/meanabs/cos，并比较 time_embed/label_emb 参数是否逐位一致。
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\Intel NPU推理后端自建")
COMFY = r"D:\ComfyUI_windows_portable_intel\ComfyUI"
CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"
INDEX = str(ROOT / "artifacts" / "blobs" / "136x240_dyn" / "index.json")
OUT_JSON = ROOT / "artifacts" / "dynamic" / "results" / "comfy_loader_parity.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, COMFY)

import torch  # noqa: E402


def mem_info():
    try:
        import psutil
        p = psutil.Process().memory_info().rss / 1048576
        avail = psutil.virtual_memory().available / 1048576
        return f"rss={p:.0f}MB avail={avail:.0f}MB"
    except Exception:
        return ""


def small_state(unet):
    return {n: p.detach().clone() for n, p in unet.named_parameters()
            if n.startswith(("time_embed", "label_emb"))}


def prepare_neg(model, raw_neg, device, latent_shape=(1, 4, 240, 135)):
    import comfy.sampler_helpers as sh
    import comfy.samplers as cs
    noise = torch.zeros(latent_shape, dtype=torch.float32, device=device)
    conds = {"negative": sh.convert_cond(raw_neg)}
    conds = cs.process_conds(model.model, noise, conds, device, latent_image=None,
                             denoise_mask=None, seed=1)
    return conds["negative"]


def run_gpu_branch(model, x, sigma, neg_conds):
    import comfy.samplers as cs
    inner = model.model
    inner.current_patcher = model
    with torch.no_grad():
        out = cs.calc_cond_batch(inner, [neg_conds], x, sigma, model.model_options)[0]
    torch.xpu.synchronize()
    return out.detach().float().cpu().numpy().copy()


def diff(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    denom = float(np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel()))
    cos = float(np.dot(a.ravel().astype(np.float64), b.ravel().astype(np.float64)) / denom) if denom else None
    return {"maxabs": float(np.abs(d).max()), "meanabs": float(np.abs(d).mean()),
            "rms": float(np.sqrt((d * d).mean())), "cos": cos}


def main():
    import base64, io
    raw = (ROOT / "artifacts" / "layout" / "_sample_trace_lora.b64").read_text(encoding="utf-8").strip()
    tr = np.load(io.BytesIO(base64.b64decode(raw)))
    ctx_neg_np = tr["ctx_neg"].astype(np.float32)
    neg_pool_cpu = torch.from_numpy(tr["y_neg"][:, :1280].astype(np.float32))

    t_all = time.perf_counter()
    from npux.diffusion.dyn_runtime import DynamicUNetRuntime
    rt = DynamicUNetRuntime(CKPT, INDEX, loras=[(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)],
                            log=print, load_graphs=False, keep_heavy=False, transpose=True)
    rt.load(with_graphs=False)
    print(f"[1] pool ready {time.perf_counter()-t_all:.1f}s (fill {rt.pool_fill_time:.1f}s) | {mem_info()}",
          flush=True)

    import comfy.sd
    import comfy.samplers
    import comfy.sample
    import comfy.model_management as mm
    import folder_paths
    from npux.dynamic.comfy_hooks import (PoolWeightSource, install_pool_weights,
                                              wrap_unet_transposed_forward)

    # 固定输入：与并行采样脚本第 0 步同尺寸（240×135 latent 经 8 对齐）
    torch.manual_seed(1234)
    x = torch.randn((1, 4, 240, 135), dtype=torch.float32) * 14.6146
    x = x.to("xpu")
    sigma = torch.tensor([14.614639282226562], dtype=torch.float32, device="xpu")
    neg_c_xpu = torch.from_numpy(ctx_neg_np.copy()).to("xpu")
    neg_pool_xpu = neg_pool_cpu.to("xpu")

    # ---- A) 常规 ComfyUI 加载 + 池钩子 ----
    mm.unload_all_models()
    t0 = time.perf_counter()
    cfg = comfy.sd.load_checkpoint_guess_config(
        CKPT, output_vae=False, output_clip=False,
        embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model_n = cfg[0]
    unet_n = model_n.model.diffusion_model.eval()
    t_load_normal = time.perf_counter() - t0
    st_n = small_state(unet_n)
    xpu_loaded = torch.xpu.memory_allocated() / 1e6
    print(f"[A] normal load {t_load_normal:.2f}s xpu={xpu_loaded:.0f}MB | {mem_info()}", flush=True)
    source_n = PoolWeightSource.from_dyn_unet(rt)
    hs_n = install_pool_weights(unet_n, source_n, drop_weights=True, log=print)
    wrap_unet_transposed_forward(unet_n)
    gc.collect(); torch.xpu.empty_cache(); torch.xpu.synchronize()
    xpu_after_n = torch.xpu.memory_allocated() / 1e6
    raw_neg = [[neg_c_xpu, {"pooled_output": neg_pool_xpu}]]
    neg_n = prepare_neg(model_n, raw_neg, x.device)
    t0 = time.perf_counter()
    out_n = run_gpu_branch(model_n, x, sigma, neg_n)
    t_gpu_normal = time.perf_counter() - t0
    print(f"[A] normal+hooks GPU forward {t_gpu_normal:.2f}s xpu_after_drop={xpu_after_n:.1f}MB "
          f"| {mem_info()}", flush=True)

    # 卸载常规模型
    del unet_n, model_n, cfg
    mm.unload_all_models()
    gc.collect(); torch.xpu.empty_cache(); torch.xpu.synchronize()
    print(f"[A] after unload | {mem_info()}", flush=True)

    # ---- B) meta 设备池加载器 ----
    from npux.dynamic.comfy_loader import load_sdxl_unet_from_pool
    t0 = time.perf_counter()
    model_m, unet_m, linfo = load_sdxl_unet_from_pool(rt, CKPT, log=print)
    t_load_meta = time.perf_counter() - t0
    st_m = small_state(unet_m)
    print(f"[B] meta loader {t_load_meta:.2f}s xpu={linfo['xpu_mem_after_load_mb']:.1f}MB | {mem_info()}",
          flush=True)

    small_diff = {}
    for k in st_n:
        a = st_n[k].float().cpu().numpy(); b = st_m[k].float().cpu().numpy()
        small_diff[k] = {"maxabs": float(np.abs(a - b).max()), "equal": bool(np.array_equal(a, b))}

    neg_m = prepare_neg(model_m, raw_neg, x.device)
    t0 = time.perf_counter()
    out_m = run_gpu_branch(model_m, x, sigma, neg_m)
    t_gpu_meta = time.perf_counter() - t0
    t0 = time.perf_counter()
    out_m2 = run_gpu_branch(model_m, x, sigma, neg_m)
    t_gpu_meta2 = time.perf_counter() - t0
    print(f"[B] meta loader GPU forward {t_gpu_meta:.2f}s / repeat {t_gpu_meta2:.2f}s | {mem_info()}",
          flush=True)

    res = {
        "normal_load_s": round(t_load_normal, 2),
        "meta_load_s": round(t_load_meta, 2),
        "normal_xpu_loaded_mb": round(xpu_loaded, 1),
        "normal_xpu_after_drop_mb": round(xpu_after_n, 1),
        "meta_xpu_after_load_mb": linfo["xpu_mem_after_load_mb"],
        "normal_gpu_forward_s": round(t_gpu_normal, 2),
        "meta_gpu_forward_s": round(t_gpu_meta, 2),
        "meta_gpu_forward_repeat_s": round(t_gpu_meta2, 2),
        "gpu_out_normal_vs_meta": diff(out_n, out_m),
        "gpu_out_meta_repeat": diff(out_m, out_m2),
        "small_params_equal": bool(all(v["equal"] for v in small_diff.values())),
        "small_params_diff": small_diff,
        "meta_loader_info": {k: v for k, v in linfo.items()
                             if k not in ("controller", "source", "metadata")},
        "total_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("normal vs meta GPU branch:", res["gpu_out_normal_vs_meta"], flush=True)
    print("meta repeat determinism:", res["gpu_out_meta_repeat"], flush=True)
    print("small params equal:", res["small_params_equal"], flush=True)
    print("wrote", OUT_JSON, flush=True)
    rt.close()


if __name__ == "__main__":
    main()