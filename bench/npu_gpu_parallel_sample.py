"""NPU + GPU 真并行采样：NPU 跑 CFG 正向分支（B4 模板常驻），GPU 跑负向分支。

在 ComfyUI 自带 KSampler 采样循环里挂 sampler_calc_cond_batch_function 钩子：
  hook 收到 conds=[positive, negative]（sampling_function 内 conds=[cond, uncond_]）
  后台线程：NPU TemplateUNetRuntime 算 positive eps -> denoised_npu
  主线程：  comfy.samplers.calc_cond_batch(model,[conds[1]],...) 走 XPU GPU 算 negative
  两分支并发，返回 [denoised_npu, denoised_gpu] 给 ComfyUI CFG + euler_ancestral。
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"E:\Intel NPU推理后端自建")
COMFY = r"D:\ComfyUI_windows_portable_intel\ComfyUI"
sys.path.insert(0, COMFY)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors import safe_open
from psutil import Process as _PsProcess, virtual_memory as _vmem

_proc = _PsProcess()


def _mem():
    mi = _proc.memory_info()
    vm = _vmem()
    return (f"rss={mi.rss/1048576:.0f}MB avail={vm.available/1048576:.0f}MB")

# 注意：TemplateUNetRuntime 的构造会先创建 zero.Runtime()，必须在 import comfy.*
# 之前完成（在 ComfyUI python 下先 import comfy 再首次 zero.Runtime() 会枚举不到
# 带 ZE_extension_graph 的 NPU 驱动）；所以 comfy 的 import 放在 main 里 rt 之后。
from npux.diffusion.tpl_runtime import TemplateUNetRuntime
from npux.diffusion.dyn_runtime import DynamicUNetRuntime
from npux.diffusion.unet import LabelEmb, TimestepEmb

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"
POS = ("tsukifox, 1girl, fox ears, animal ear fluff, white hair, very long hair, purple eyes, "
       "hair ornament, star hair ornament, white dress, standing on rooftop, city skyline at dusk, "
       "dramatic clouds, cinematic lighting, masterpiece, best quality, very aesthetic")
NEG = "lowres, worst quality, bad anatomy, bad hands, extra fingers, watermark, text"


def pad8(x):
    _b, _c, h, w = x.shape
    ph, pw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    if (ph, pw) == (h, w):
        return x
    return torch.nn.functional.pad(x, (0, pw - w, 0, ph - h))


def load_trace():
    raw = (ROOT / "artifacts" / "layout" / "_sample_trace_lora.b64").read_text(encoding="utf-8").strip()
    return np.load(io.BytesIO(base64.b64decode(raw)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "npu_gpu_parallel_sample.png"))
    ap.add_argument("--save-latent", default=str(ROOT / "artifacts" / "layout" / "_npu_gpu_parallel_latent.npy"))
    ap.add_argument("--stop-after-sample", action="store_true")
    ap.add_argument("--runtime", choices=["tpl", "dyn"], default="tpl",
                    help="NPU 运行时：tpl=缓存静态模板（旧路径），dyn=方案2动态权重共享 DRAM 池")
    args = ap.parse_args()

    # 0) 先创建 NPU 运行时（首次 zero.Runtime 必须在 comfy/torch xpu 初始化前）
    tpl_dir = ROOT / "artifacts" / "blobs" / "136x240_tpl"
    lay_dir = ROOT / "artifacts" / "layout"
    loras = [(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)]
    if args.runtime == "dyn":
        index_path = ROOT / "artifacts" / "blobs" / "136x240_dyn" / "index.json"
        rt = DynamicUNetRuntime(CKPT, str(index_path), loras=loras, log=print,
                                load_graphs=False)
        print("NPU DynamicUNetRuntime created (zero.Runtime init before comfy import)", flush=True)
    else:
        rt = TemplateUNetRuntime(CKPT, str(tpl_dir), str(lay_dir), (136, 240), loras=loras, transpose=True)
        print("NPU TemplateUNetRuntime created (zero.Runtime init before comfy import)", flush=True)

    # 1) ComfyUI XPU 模型 + CLIP + LoRA
    import comfy.sd
    import comfy.utils
    import comfy.sample
    import comfy.samplers
    import folder_paths
    import comfy.model_management as mm

    z = load_trace()
    ts = z["t"].astype(np.float32)
    tr_sigmas = z["sigmas"].astype(np.float32)
    final_ref = z["final"].astype(np.float32)
    ctx_pos_np = z["ctx_pos"].astype(np.float32)
    ctx_neg_np = z["ctx_neg"].astype(np.float32)
    y_pos_t = torch.from_numpy(z["y_pos"].astype(np.float32))
    y_neg_t = torch.from_numpy(z["y_neg"].astype(np.float32))
    print(f"trace: steps={len(ts)} ctx_pos={ctx_pos_np.shape} y_pos={tuple(y_pos_t.shape)}", flush=True)

    # 1) ComfyUI XPU 模型 + CLIP + LoRA
    mm.unload_all_models()
    t0 = time.perf_counter()
    cfg = comfy.sd.load_checkpoint_guess_config(
        CKPT, output_vae=False, output_clip=True,
        embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model, clip = cfg[0], cfg[1]
    for p in (LORA_HYPER, LORA_TSUKI):
        model, clip = comfy.sd.load_lora_for_models(
            model, clip, comfy.utils.load_torch_file(p, safe_load=True), 0.8, 0.8)
    print(f"ComfyUI model+clip+2LoRA loaded {time.perf_counter()-t0:.1f}s | {_mem()}", flush=True)

    def enc(text):
        toks = clip.tokenize(text)
        cond, pooled = clip.encode_from_tokens(toks, return_pooled=True)
        return cond, pooled

    pos_c, pos_pool = enc(POS)
    neg_c, neg_pool = enc(NEG)
    torch.cpu.synchronize() if hasattr(torch.cpu, "synchronize") else None
    # 对拍：live CLIP 的 positive 应匹配 trace ctx_pos
    d_pos = float((pos_c.float().cpu() - torch.from_numpy(ctx_pos_np)).abs().max())
    d_neg = float((neg_c.float().cpu() - torch.from_numpy(ctx_neg_np)).abs().max())
    print(f"ctx check: |live_pos - trace_ctx_pos|={d_pos:.4g}  |live_neg - trace_ctx_neg|={d_neg:.4g}", flush=True)
    if d_pos > 1.0 or d_neg > 1.0:
        print("WARNING: trace ctx mismatch, using live CLIP conds for NPU", flush=True)
        ctx_pos_np = pos_c.float().cpu().numpy().astype(np.float32)
        y_pos_t = pos_pool.float().cpu()
    del clip, cfg
    gc.collect()

    # 2) NPU 常驻/加载（与单跑同一路径；transpose 复用 136x240 模板）
    t0 = time.perf_counter()
    rt.load()
    if args.runtime == "dyn":
        print(f"NPU dyn pool+graphs load {time.perf_counter()-t0:.1f}s "
              f"(load_time={rt.load_time:.1f}s pool_fill={rt.pool_fill_time:.1f}s "
              f"graph_load={rt.graph_load_time:.1f}s)", flush=True)
    else:
        print(f"NPU B4 24 段模板重写+加载 {time.perf_counter()-t0:.1f}s (load_time={rt.load_time:.1f}s)", flush=True)
    # 在主线程序创建每个 graph 的 command queue / 复用 command list，
    # 避免第一次真正在 worker 线程跑时与 GPU 首次加载争抢导致设备丢失。
    t0 = time.perf_counter()
    n_pre = 0
    for nm, net in rt.nets.items():
        if net is None:
            continue
        net._ensure_pipeline()
        net._exec_list()
        n_pre += 1
    print(f"NPU {n_pre} 段 queue / exec-list 预建 {time.perf_counter()-t0:.2f}s | {_mem()}", flush=True)

    # adm 权重（NPU 侧 t/y embedding）
    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()  # noqa: E731
        te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")

    h, w = 240, 135
    npu_records = []
    state = {"step": 0}

    def npu_run_unet(xc_t, emb_t):
        # xc_t: CPU float32 (1,4,h,w) 已经是 UNet 输入（x/sqrt(sigma^2+1)）
        xp = pad8(xc_t.transpose(-1, -2)).contiguous()
        emb_np = emb_t.detach().float().cpu().numpy().astype(np.float32)
        t0 = time.perf_counter()
        out = rt.run(xp.numpy(), 0.0, ctx_pos_np, emb=emb_np)
        t1 = time.perf_counter()
        o = torch.from_numpy(out)[:, :, :w, :h].transpose(-1, -2).contiguous()
        return o, t1 - t0

    def hook(call_args):
        conds = call_args["conds"]
        x = call_args["input"]          # sampler-space x, xpu tensor
        sigma = call_args["sigma"]      # tensor([sigma_i], device=xpu)
        model_i = call_args["model"]
        mo = call_args["model_options"]
        i = state["step"]
        sig_val = float(sigma.reshape(-1)[0].detach().cpu().item())
        t_val = float(ts[i])
        if i < len(tr_sigmas):
            if abs(sig_val - float(tr_sigmas[i])) > 2e-2:
                print(f"WARNING step {i}: sigma {sig_val} vs trace {tr_sigmas[i]}", flush=True)
        xc_cpu = (x.detach().float() / ((sig_val * sig_val + 1.0) ** 0.5)).cpu()
        with torch.no_grad():
            emb_t = te(torch.tensor([t_val])) + le(y_pos_t)
        res = {}

        def worker():
            res["t0"] = time.perf_counter()
            try:
                res["out"], res["dt"] = npu_run_unet(xc_cpu, emb_t)
            except Exception as e:
                res["err"] = repr(e)
            res["t1"] = time.perf_counter()

        t_hook0 = time.perf_counter()
        th = threading.Thread(target=worker)
        th.start()
        t_gpu0 = time.perf_counter()
        out_gpu = comfy.samplers.calc_cond_batch(model_i, [conds[1]], x, sigma, mo)[0]
        t_gpu1 = time.perf_counter()
        th.join()
        t_end = time.perf_counter()
        if "err" in res:
            raise RuntimeError("NPU branch failed: " + res["err"])
        eps_np = res["out"].to(device=x.device, dtype=torch.float32)
        den_npu = (x.float() - eps_np * sig_val).to(dtype=out_gpu.dtype)
        t_npu0, t_npu1 = res["t0"], res["t1"]
        npu_records.append({"step": i, "sigma": sig_val, "t": t_val,
                            "npu_dt": res["dt"], "gpu_dt": t_gpu1 - t_gpu0,
                            "wall_dt": t_end - t_hook0,
                            "overlap": max(0.0, min(t_npu1, t_gpu1) - max(t_npu0, t_gpu0)),
                            "npu_absmax": float(eps_np.abs().max().cpu()),
                            "gpu_absmax": float(out_gpu.abs().max().cpu())})
        print(f"  step {i+1}/{args.steps} sigma {sig_val:7.3f} t {t_val:.0f} "
              f"NPU {res['dt']:5.2f}s  GPU {t_gpu1-t_gpu0:5.2f}s  wall {t_end-t_hook0:5.2f}s "
              f"overlap {npu_records[-1]['overlap']:5.2f}s  npu_epsmax {npu_records[-1]['npu_absmax']:.3f} "
              f"gpu_denmax {npu_records[-1]['gpu_absmax']:.3f} | {_mem()}", flush=True)
        state["step"] += 1
        return [den_npu, out_gpu]

    model.model_options["sampler_calc_cond_batch_function"] = hook

    lat_samples = torch.zeros((1, 4, 240, 135))
    noise = comfy.sample.prepare_noise(lat_samples, args.seed)
    positive_live = [[pos_c, {"pooled_output": pos_pool}]]
    negative_live = [[neg_c, {"pooled_output": neg_pool}]]
    print("starting parallel sample...", flush=True)
    t0 = time.perf_counter()
    out = comfy.sample.sample(
        model, noise, args.steps, args.cfg, "euler_ancestral", "normal",
        positive_live, negative_live, lat_samples, denoise=1.0, seed=args.seed, disable_pbar=True)
    if torch.xpu.is_available():
        torch.xpu.synchronize()
    sample_time = time.perf_counter() - t0
    torch.save(out.detach().float().cpu(), ROOT / "artifacts" / "layout" / "_npu_gpu_parallel_out.pt")
    print(f"parallel sampling {args.steps} steps done {sample_time:.1f}s", flush=True)

    # 3) latent 对拍 + 保存
    out_np = out.detach().float().cpu().numpy().astype(np.float32)
    d = out_np - final_ref
    print(f"latent vs single-GPU final: RMS {np.sqrt((d**2).mean()):.4e}  "
          f"max {np.abs(d).max():.4e}  maxabs {np.abs(out_np).max():.3f}", flush=True)
    Path(args.save_latent).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.save_latent, out_np)
    print("latent saved", args.save_latent, flush=True)

    # timing summary
    if npu_records:
        npu_sum = sum(r["npu_dt"] for r in npu_records)
        gpu_sum = sum(r["gpu_dt"] for r in npu_records)
        wall_sum = sum(r["wall_dt"] for r in npu_records)
        ov_sum = sum(r["overlap"] for r in npu_records)
        print(f"timing: NPU sum {npu_sum:.2f}s  GPU sum {gpu_sum:.2f}s  hook wall sum {wall_sum:.2f}s  "
              f"overlap sum {ov_sum:.2f}s  sample total {sample_time:.2f}s", flush=True)

    if args.stop_after_sample:
        rt.close()
        return

    # 4) 解码（先释放 XPU UNet 占用）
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

    ref_path = ROOT / "artifacts" / "npu_sample_tpl_ref.png"
    if ref_path.exists():
        ref = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.float32)
        g = np.asarray(Image.open(args.out).convert("RGB"), dtype=np.float32)
        mae = float(np.abs(g - ref).mean())
        mse = float(((g - ref) ** 2).mean())
        psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-12))
        print(f"vs single-GPU baseline PNG: MAE {mae:.2f}  PSNR {psnr:.2f} dB", flush=True)

    rt.close()


if __name__ == "__main__":
    main()
