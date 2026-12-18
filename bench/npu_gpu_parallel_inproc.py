"""进程内 NPU+GPU 真并行采样：GPU/NPU 共用同一块 DRAM 原始权重池（方案 2 收尾）。

与旧版「双进程 npu_gpu_parallel_server.py」的区别：
  * NPU 分支（DynamicUNetRuntime）与 GPU 分支（ComfyUI 负向 cond）在**同一进程**；
  * 只存在一块 zeMemAllocHost DRAM 权重池（f16、已并 LoRA、3x3 空间转置），
    NPU 图零拷贝绑定它；ComfyUI UNet 的 1046 个叶子模块改为按块从同一池 staging
    到一块 XPU scratch，并释放模型原本 5.1GB 常驻 XPU 权重；
  * 默认用 comfy_loader.load_sdxl_unet_from_pool（meta 设备建结构，只实读 time_embed/label_emb
    8 个小参数，不把 5.1GB checkpoint 再读进 CPU/XPU）；`--legacy-loader` 保留旧加载方式做对照；
  * GPU 分支走与 NPU 同口径的「latent 转置 + pad8 -> UNet -> 裁剪转置回」，
    所以两边吃的是完全同一份（已转置）池权重。
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"E:\Intel NPU推理后端自建")
COMFY = r"D:\ComfyUI_windows_portable_intel\ComfyUI"
CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"
INDEX = str(ROOT / "artifacts" / "blobs" / "136x240_dyn" / "index.json")

sys.path.insert(0, str(ROOT))
sys.path.insert(0, COMFY)

import numpy as np  # noqa: E402
import torch  # noqa: E402


def load_trace():
    raw = (ROOT / "artifacts" / "layout" / "_sample_trace_lora.b64").read_text(encoding="utf-8").strip()
    return np.load(io.BytesIO(base64.b64decode(raw)))


def pad8(x):
    _b, _c, h, w = x.shape
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    if (ph, pw) == (h, w):
        return x
    return torch.nn.functional.pad(x, (0, pw - w, 0, ph - h))


def mem_info():
    try:
        import psutil
        p = psutil.Process().memory_info().rss / 1048576
        avail = psutil.virtual_memory().available / 1048576
        return f"rss={p:.0f}MB avail={avail:.0f}MB"
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "npu_gpu_parallel_inproc_sample.png"))
    ap.add_argument("--save-latent", default=str(ROOT / "artifacts" / "layout" / "_npu_gpu_parallel_latent_inproc.npy"))
    ap.add_argument("--stop-after-sample", action="store_true")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument("--pool-loader", action="store_true",
                    help="(默认已开启，保留兼容) 用 meta 设备加载器直接从池构建 UNet")
    ap.add_argument("--legacy-loader", action="store_true",
                    help="旧路径：常规 load_checkpoint_guess_config 载入 5.1GB 权重后再 drop（仅对比用）")
    ap.add_argument("--dump-intermediates", default=None,
                    help="调试：把每步 x / NPU eps / GPU out 存到该目录")
    args = ap.parse_args()

    t_all = time.perf_counter()
    z = load_trace()
    ts = z["t"].astype(np.float32)
    tr_sigmas = z["sigmas"].astype(np.float32)
    final_ref = z["final"].astype(np.float32)
    ctx_pos_np = z["ctx_pos"].astype(np.float32)
    ctx_neg_np = z["ctx_neg"].astype(np.float32)

    # ---- 1) 先构造 NPU 运行时（必须在任何 torch.xpu 调用之前）并填池/建图 ----
    print(f"[1] construct DynamicUNetRuntime (LoRA={not args.no_lora}, transpose=True)...", flush=True)
    from npux.diffusion.dyn_runtime import DynamicUNetRuntime
    loras = [] if args.no_lora else [(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)]
    keep_segs = [s.strip() for s in os.environ.get("NPUX_DYN_KEEP", "").split(",") if s.strip()]
    rt = DynamicUNetRuntime(
        CKPT, INDEX, loras=loras, log=print, load_graphs=False,
        keep_heavy=os.environ.get("NPUX_KEEP_HEAVY", "0") == "1",
        keep_segs=keep_segs, transpose=True)
    rt.load(with_graphs=True)
    n_pre = 0
    for nm, net in rt.nets.items():
        if net is None:
            continue
        net._ensure_pipeline()
        net._exec_list()
        n_pre += 1
    print(f"[1] NPU runtime ready {time.perf_counter()-t_all:.1f}s "
          f"(pool_fill={rt.pool_fill_time:.1f}s graph_load={rt.graph_load_time:.1f}s) "
          f"resident={n_pre} lazy={sum(1 for g in rt.nets.values() if g is None)} | {mem_info()}", flush=True)

    # ---- 2) 现在可以安全触发 XPU / 导入 ComfyUI ----
    print("[2] torch.xpu init & import comfy...", flush=True)
    if not torch.xpu.is_available():
        raise RuntimeError("torch.xpu 不可用")
    print("    device:", torch.xpu.get_device_name(0), "|", mem_info(), flush=True)
    import comfy.sd  # noqa: E402
    import comfy.utils  # noqa: E402
    import comfy.sample  # noqa: E402
    import comfy.samplers  # noqa: E402
    import folder_paths  # noqa: E402
    import comfy.model_management as mm  # noqa: E402
    from safetensors import safe_open  # noqa: E402
    from npux.diffusion.unet import LabelEmb, TimestepEmb  # noqa: E402
    from npux.dynamic.comfy_hooks import (  # noqa: E402
        PoolWeightSource, install_pool_weights, wrap_unet_transposed_forward)

    # 负向/正向 cond 直接用 trace（避免加载 CLIP 占 2GB）
    pos_c = torch.from_numpy(ctx_pos_np.copy())
    pos_pool = torch.from_numpy(z["y_pos"][:, :1280].astype(np.float32))
    neg_c = torch.from_numpy(ctx_neg_np.copy())
    neg_pool = torch.from_numpy(z["y_neg"][:, :1280].astype(np.float32))
    # 注意：y 后半段 adm（1280..2816）由 ComfyUI SDXL.encode_adm 按 latent 尺寸重算，
    # 与 trace 中 y 的差异约 2.4e-4，与旧脚本同口径。
    positive_live = [[pos_c, {"pooled_output": pos_pool}]]
    negative_live = [[neg_c, {"pooled_output": neg_pool}]]

    # NPU 分支 TimestepEmb/LabelEmb（与 npu_branch_server.py 相同，f32 CPU）
    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()  # noqa: E731
        te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")
    y_pos_t = torch.from_numpy(z["y_pos"].astype(np.float32))

    # ---- 3) 加载 ComfyUI 模型结构 → 池 staging 钩子 → 释放常驻权重 ----
    mm.unload_all_models()
    t0 = time.perf_counter()
    use_pool_loader = not args.legacy_loader
    if use_pool_loader:
        from npux.dynamic.comfy_loader import load_sdxl_unet_from_pool
        xpu_mem_before = torch.xpu.memory_allocated() / 1e6
        model, unet, linfo = load_sdxl_unet_from_pool(rt, CKPT, log=print)
        source = linfo["source"]
        controller = linfo["controller"]
        hook_stats = {"bytes_dropped": linfo["hook_bytes_dropped"], "controller": controller}
        wrap_stats = linfo["wrap_stats"]
        xpu_mem_loaded = xpu_mem_before
        xpu_mem_after = linfo["xpu_mem_after_load_mb"]
        print(f"[3] meta pool loader done {time.perf_counter()-t0:.2f}s "
              f"(extra_params={linfo['extra_params_replaced']} {linfo['extra_bytes_loaded']/1e6:.1f}MB, "
              f"meta_left={linfo['meta_params_left']}) | {mem_info()}", flush=True)
        print(f"[3] pool hooks installed: drop {hook_stats['bytes_dropped']/1e6:.1f}MB, "
              f"xpu mem {xpu_mem_loaded:.0f}->{xpu_mem_after:.0f}MB | {mem_info()}", flush=True)
    else:
        cfg = comfy.sd.load_checkpoint_guess_config(
            CKPT, output_vae=False, output_clip=False,
            embedding_directory=folder_paths.get_folder_paths("embeddings"))
        model = cfg[0]
        unet = model.model.diffusion_model.eval()
        print(f"[3] ComfyUI UNet loaded {time.perf_counter()-t0:.1f}s | {mem_info()}", flush=True)
        xpu_mem_loaded = torch.xpu.memory_allocated() / 1e6

        source = PoolWeightSource.from_dyn_unet(rt)
        hook_stats = install_pool_weights(unet, source, drop_weights=True, log=print)
        controller = hook_stats["controller"]
        wrap_stats = wrap_unet_transposed_forward(unet)
        gc.collect()
        torch.xpu.empty_cache()
        torch.xpu.synchronize()
        xpu_mem_after = torch.xpu.memory_allocated() / 1e6
        print(f"[3] pool hooks installed: drop {hook_stats['bytes_dropped']/1e6:.1f}MB, "
              f"xpu mem {xpu_mem_loaded:.0f}->{xpu_mem_after:.0f}MB | {mem_info()}", flush=True)

    # ---- 4) 采样 hook：负向分支 GPU（池 staging），正向分支 NPU 同进程线程 ----
    h, w = 240, 135
    records = []
    state = {"step": 0}

    def hook(call_args):
        conds = call_args["conds"]
        x = call_args["input"]
        sigma = call_args["sigma"]
        model_i = call_args["model"]
        mo = call_args["model_options"]
        i = state["step"]
        sig_val = float(sigma.reshape(-1)[0].detach().cpu().item())
        if i == 0 and args.dump_intermediates:
            print(f"    [debug] step0 sigma full={sig_val!r} x_dtype={x.dtype} x_dev={x.device} "
                  f"x_hash={float(x.float().sum().cpu()):.9f}", flush=True)
        t_val = float(ts[i])
        if i < len(tr_sigmas) and abs(sig_val - float(tr_sigmas[i])) > 2e-2:
            print(f"WARNING step {i}: sigma {sig_val} vs trace {tr_sigmas[i]}", flush=True)
        xc_np = (x.detach().float() / ((sig_val * sig_val + 1.0) ** 0.5)).cpu().numpy().astype(np.float32)
        res = {}

        def worker():
            res["t0"] = time.perf_counter()
            try:
                xc_t = torch.from_numpy(np.ascontiguousarray(xc_np, dtype=np.float32))
                with torch.no_grad():
                    emb_t = te(torch.tensor([float(t_val)])) + le(y_pos_t)
                xp = pad8(xc_t.transpose(-1, -2)).contiguous()
                emb_np = emb_t.detach().float().numpy().astype(np.float32)
                tc0 = time.perf_counter()
                out = rt.run(xp.numpy(), 0.0, ctx_pos_np, emb=emb_np)
                res["sdt"] = time.perf_counter() - tc0
                eps = torch.from_numpy(out)[:, :, :w, :h].transpose(-1, -2).contiguous().numpy().astype(np.float32)
                res["eps"] = eps
            except Exception as e:  # noqa: BLE001
                res["err"] = repr(e)
            res["t1"] = time.perf_counter()

        t_hook0 = time.perf_counter()
        th = threading.Thread(target=worker, name=f"npu-step{i}")
        th.start()
        source.reset_stats()
        if controller is not None:
            controller.reset_stats()
        t_gpu0 = time.perf_counter()
        out_gpu = comfy.samplers.calc_cond_batch(model_i, [conds[1]], x, sigma, mo)[0]
        if os.environ.get("NPUX_SYNC_GPU") == "1":
            torch.xpu.synchronize()
        t_gpu1 = time.perf_counter()
        gpu_block = controller.stats() if controller is not None else None
        print(f"    [step {i}] GPU branch returned in {t_gpu1 - t_gpu0:.2f}s, waiting NPU...", flush=True)
        th.join()
        t_end = time.perf_counter()
        if "err" in res:
            raise RuntimeError(f"NPU inproc branch failed: {res['err']}")
        eps_t = torch.from_numpy(res["eps"]).to(device=x.device, dtype=torch.float32)
        if args.dump_intermediates:
            dd = Path(args.dump_intermediates)
            dd.mkdir(parents=True, exist_ok=True)
            np.save(dd / f"step{i}_x.npy", x.detach().float().cpu().numpy())
            np.save(dd / f"step{i}_eps_npu.npy", res["eps"])
            np.save(dd / f"step{i}_gpu_out.npy", out_gpu.detach().float().cpu().numpy())
        den_npu = (x.float() - eps_t * sig_val).to(dtype=out_gpu.dtype)
        rec = {"step": i, "sigma": sig_val, "t": t_val,
               "npu_compute_dt": res["sdt"], "npu_thread_dt": res["t1"] - res["t0"],
               "gpu_dt": t_gpu1 - t_gpu0, "wall_dt": t_end - t_hook0,
               "npu_epsmax": float(eps_t.abs().max().cpu()),
               "gpu_denmax": float(out_gpu.abs().max().cpu()),
               "block": gpu_block}
        records.append(rec)
        print(f"  step {i+1}/{args.steps} sigma {sig_val:7.3f} t {t_val:.0f} "
              f"NPU {rec['npu_compute_dt']:5.2f}s  GPU {rec['gpu_dt']:5.2f}s  "
              f"wall {rec['wall_dt']:5.2f}s | {mem_info()}", flush=True)
        if gpu_block is not None:
            print(f"      staging: {gpu_block['stage_count']} blocks {gpu_block['stage_bytes']/1e6:.0f}MB "
                  f"stage_wall {gpu_block['stage_s']:.2f}s", flush=True)
        state["step"] += 1
        return [den_npu, out_gpu]

    if args.dump_intermediates:
        try:
            import comfy.samplers as _cs
            _sched = _cs.calculate_sigmas(model.model.model_sampling, "normal", args.steps)
            print(f"    [debug] model={type(model.model).__name__} "
                  f"sampling={type(model.model.model_sampling).__name__} "
                  f"sigma_max={float(model.model.model_sampling.sigma_max):.9g} "
                  f"sigmas={[float(v) for v in _sched[:3]]}", flush=True)
        except Exception as _e:
            print("    [debug] sched print failed", _e, flush=True)
    model.model_options["sampler_calc_cond_batch_function"] = hook

    lat_samples = torch.zeros((1, 4, 240, 135))
    noise = comfy.sample.prepare_noise(lat_samples, args.seed)
    print("starting parallel sample...", flush=True)
    t0 = time.perf_counter()
    out = comfy.sample.sample(
        model, noise, args.steps, args.cfg, "euler_ancestral", "normal",
        positive_live, negative_live, lat_samples, denoise=1.0, seed=args.seed, disable_pbar=True)
    if torch.xpu.is_available():
        torch.xpu.synchronize()
    sample_time = time.perf_counter() - t0
    print(f"parallel sampling {args.steps} steps done {sample_time:.1f}s | {mem_info()}", flush=True)

    out_np = out.detach().float().cpu().numpy().astype(np.float32)
    d = out_np - final_ref
    print(f"latent vs single-GPU final: RMS {np.sqrt((d**2).mean()):.4e}  "
          f"max {np.abs(d).max():.4e}  maxabs {np.abs(out_np).max():.3f}", flush=True)
    # 与旧双进程并行结果对比（如果存在）
    old_lat = ROOT / "artifacts" / "layout" / "_npu_gpu_parallel_latent_dyn10_fuse.npy"
    old_cmp = None
    if old_lat.exists() and args.steps == 10:
        try:
            old = np.load(old_lat).astype(np.float32)
            if old.shape == out_np.shape:
                dd = out_np - old
                old_cmp = {"rms": float(np.sqrt((dd**2).mean())), "maxabs": float(np.abs(dd).max())}
                print(f"latent vs old 2-process parallel: RMS {old_cmp['rms']:.4e} maxabs {old_cmp['maxabs']:.4e}", flush=True)
        except Exception as e:
            print("compare old parallel failed:", e, flush=True)
    np.save(args.save_latent, out_np)
    print("latent saved", args.save_latent, flush=True)

    if records:
        npu_sum = sum(r["npu_compute_dt"] for r in records)
        gpu_sum = sum(r["gpu_dt"] for r in records)
        wall_sum = sum(r["wall_dt"] for r in records)
        print(f"timing: NPU compute sum {npu_sum:.2f}s  GPU sum {gpu_sum:.2f}s  "
              f"hook wall sum {wall_sum:.2f}s  sample total {sample_time:.2f}s "
              f"speedup_vs_191s={191.0/sample_time:.2f}x", flush=True)

    # 保存结果摘要
    res_json = {
        "steps": args.steps, "cfg": args.cfg, "seed": args.seed, "loras": [not args.no_lora],
        "sample_time_s": round(sample_time, 2),
        "npu_compute_sum_s": round(sum(r["npu_compute_dt"] for r in records), 2),
        "gpu_sum_s": round(sum(r["gpu_dt"] for r in records), 2),
        "hook_wall_sum_s": round(sum(r["wall_dt"] for r in records), 2),
        "xpu_mem_loaded_mb": round(xpu_mem_loaded, 1),
        "xpu_mem_after_drop_mb": round(xpu_mem_after, 1),
        "records": records,
        "loader": "meta_pool" if use_pool_loader else "legacy_checkpoint",
        "old_parallel_cmp": old_cmp,
        "wrapped_padded_shapes": wrap_stats["padded_shapes"],
        "total_s": round(time.perf_counter() - t_all, 1),
    }
    out_json = ROOT / "artifacts" / "dynamic" / "results" / f"inproc_parallel_{args.steps}step.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_json, flush=True)

    if args.stop_after_sample:
        rt.close()
        return

    del model, positive_live, negative_live
    gc.collect()
    mm.unload_all_models()
    if torch.xpu.is_available():
        torch.xpu.empty_cache()
    from npux.diffusion.vae import VaeDecoder
    from PIL import Image
    t0 = time.perf_counter()
    dec = VaeDecoder(dtype="bfloat16", device="xpu")
    with torch.no_grad():
        img = dec.decode(torch.from_numpy(out_np))
    img = (img.float() / 2 + 0.5).clamp(0, 1)
    print(f"VAE decode {time.perf_counter()-t0:.1f}s out {tuple(img.shape)}", flush=True)
    arr = (img[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(args.out)
    print("saved", args.out, flush=True)
    rt.close()


if __name__ == "__main__":
    main()