"""NPU + GPU 双进程真并行采样（主交付脚本）。

- NPU 进程：bench/npu_branch_server.py 用项目 venv python 运行，常驻 B4 模板，
  负责 CFG 正向分支（positive）；独立进程对应 p12 第十三节验证过的真并发形态。
- GPU 进程（本脚本，ComfyUI python）：跑 ComfyUI KSampler，用
  sampler_calc_cond_batch_function 钩子把负向分支留给 calc_cond_batch(model,[uncond],...)
  （XPU GPU），同时后台线程把 xc/t 通过 named pipe 发给 NPU 进程，收 eps 后算 denoised_pos。
- 两分支每步并发完成后交回 ComfyUI 做 CFG + euler_ancestral 更新。
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import os
import subprocess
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
from multiprocessing.connection import Client

import comfy.sd
import comfy.utils
import comfy.sample
import comfy.samplers
import folder_paths
import comfy.model_management as mm
from safetensors import safe_open

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"
POS = ("tsukifox, 1girl, fox ears, animal ear fluff, white hair, very long hair, purple eyes, "
       "hair ornament, star hair ornament, white dress, standing on rooftop, city skyline at dusk, "
       "dramatic clouds, cinematic lighting, masterpiece, best quality, very aesthetic")
NEG = "lowres, worst quality, bad anatomy, bad hands, extra fingers, watermark, text"
PIPE = r"\\.\pipe\npux_parallel"
AUTHKEY = b"npux-parallel"
VENV_PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
SERVER = str(ROOT / "bench" / "npu_branch_server.py")
READY = ROOT / "artifacts" / "layout" / "_npu_server_ready.txt"
SERVER_LOG = ROOT / "artifacts" / "layout" / "_npu_server.log"


def load_trace():
    raw = (ROOT / "artifacts" / "layout" / "_sample_trace_lora.b64").read_text(encoding="utf-8").strip()
    return np.load(io.BytesIO(base64.b64decode(raw)))


def start_npu_server():
    if READY.exists():
        READY.unlink()
    logf = open(SERVER_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen([VENV_PY, "-u", SERVER], cwd=str(ROOT),
                            stdout=logf, stderr=subprocess.STDOUT)
    print(f"spawned NPU server pid={proc.pid}, log={SERVER_LOG}", flush=True)
    return proc, logf


def wait_server_ready(proc, timeout=900):
    t0 = time.time()
    last = 0
    while not READY.exists():
        if proc.poll() is not None:
            raise RuntimeError(f"NPU server exited early code={proc.returncode}, see {SERVER_LOG}")
        if time.time() - t0 > timeout:
            raise RuntimeError("NPU server ready timeout")
        if time.time() - last > 30:
            print(f"  waiting NPU server templates... {time.time()-t0:.0f}s", flush=True)
            last = time.time()
        time.sleep(1.0)
    conn = Client(PIPE, authkey=AUTHKEY)
    msg = conn.recv()
    assert msg[0] == "ready", msg
    print(f"NPU server ready + connected in {time.time()-t0:.1f}s", flush=True)
    return conn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "npu_gpu_parallel_sample.png"))
    ap.add_argument("--save-latent", default=str(ROOT / "artifacts" / "layout" / "_npu_gpu_parallel_latent.npy"))
    ap.add_argument("--stop-after-sample", action="store_true")
    ap.add_argument("--no-server", action="store_true", help="假定已有 server 在监听，不新起进程")
    args = ap.parse_args()

    z = load_trace()
    ts = z["t"].astype(np.float32)
    tr_sigmas = z["sigmas"].astype(np.float32)
    final_ref = z["final"].astype(np.float32)
    ctx_pos_np = z["ctx_pos"].astype(np.float32)
    ctx_neg_np = z["ctx_neg"].astype(np.float32)
    ctx_pos_server = ctx_pos_np
    print(f"trace: steps={len(ts)} ctx_pos={ctx_pos_np.shape}", flush=True)

    # ComfyUI XPU 模型 + LoRA（不加载 CLIP：直接复用已修正顺序的 trace conds，省 ~2GB 内存）
    mm.unload_all_models()
    t0 = time.perf_counter()
    cfg = comfy.sd.load_checkpoint_guess_config(
        CKPT, output_vae=False, output_clip=False,
        embedding_directory=folder_paths.get_folder_paths("embeddings"))
    model = cfg[0]
    for p in (LORA_HYPER, LORA_TSUKI):
        model, _ = comfy.sd.load_lora_for_models(
            model, None, comfy.utils.load_torch_file(p, safe_load=True), 0.8, 0.8)
    print(f"ComfyUI model+2LoRA loaded {time.perf_counter()-t0:.1f}s", flush=True)
    # trace 的 y 是 UNet 的 2816 维 adm 输入：前 1280 维是 CLIP pooled_output，
    # 后 1536 维由 ComfyUI SDXL.encode_adm 按 latent 宽高/提示类型重算（实测与 trace 差 2.4e-4）。
    pos_c = torch.from_numpy(ctx_pos_np.copy())
    pos_pool = torch.from_numpy(z["y_pos"][:, :1280].astype(np.float32))
    neg_c = torch.from_numpy(ctx_neg_np.copy())
    neg_pool = torch.from_numpy(z["y_neg"][:, :1280].astype(np.float32))
    print("using trace conds directly (pos/neg shapes %s/%s)" % (tuple(pos_c.shape), tuple(neg_c.shape)), flush=True)

    # 永久合并 LoRA 到 XPU 权重并清空 patches：否则首次前向 patch_weight_to_device
    # 会把 5.1GB 原始权重备份到 CPU（model.patcher.backup），32GB 机器上直接吃穿内存。
    def merge_lora_permanently(model):
        dev = next(model.model.parameters()).device
        t0m = time.perf_counter()
        n = 0
        for k in list(model.patches.keys()):
            w = model.patch_weight_to_device(k, device_to=dev, return_weight=True)
            comfy.utils.set_attr_param(model.model, k, w)
            model.patches.pop(k)
            n += 1
        gc.collect()
        if torch.xpu.is_available():
            torch.xpu.empty_cache()
        print(f"merged {n} LoRA weight patches in {time.perf_counter()-t0m:.1f}s "
              f"(remaining patches={len(model.patches)})", flush=True)

    merge_lora_permanently(model)
    # load_lora_for_models 每次 clone 都把旧 patcher 挂在 parent 链上并保留前一次 LoRA
    # patches（Hyper 的 1.57GB CPU 张量）。合并完就不再需要旧链，清掉释放内存。
    if os.environ.get("NPUX_NO_PARENT_CLEAR") == "1":
        print("kept parent patcher chain (NPUX_NO_PARENT_CLEAR=1)", flush=True)
    else:
        pa = getattr(model, "parent", None)
        while pa is not None:
            try:
                pa.patches.clear()
            except Exception:
                pass
            nxt = getattr(pa, "parent", None)
            try:
                pa.parent = None
            except Exception:
                pass
            pa = nxt
        try:
            model.parent = None
        except Exception:
            pass
        gc.collect()
        if torch.xpu.is_available():
            torch.xpu.empty_cache()
        print("cleared parent patcher chain (CPU LoRA patch tensors released)", flush=True)

    # 预热 XPU 负向分支：首次 forward 会临时多占 ~4-6GB（JIT/oneDNN 工作区），
    # 放在启动 NPU 服务端之前做，避免与常驻 NPU 模板叠加造成内存压力/掉卡。
    positive_live = [[pos_c, {"pooled_output": pos_pool}]]
    negative_live = [[neg_c, {"pooled_output": neg_pool}]]

    def warmup_gpu_branch():
        def whook(a):
            conds_a = a["conds"]; xa = a["input"]; sig_a = a["sigma"]
            ma = a["model"]; mo_a = a["model_options"]
            og = comfy.samplers.calc_cond_batch(ma, [conds_a[1]], xa, sig_a, mo_a)[0]
            if torch.xpu.is_available():
                torch.xpu.synchronize()
            return [og, og]
        model.model_options["sampler_calc_cond_batch_function"] = whook
        zx = torch.zeros((1, 4, 240, 135))
        tw = time.perf_counter()
        try:
            comfy.sample.sample(model, zx, 1, 1.8, "euler_ancestral", "normal",
                                positive_live, negative_live, zx, denoise=1.0,
                                seed=20261214, disable_pbar=True)
        finally:
            model.model_options.pop("sampler_calc_cond_batch_function", None)
        if torch.xpu.is_available():
            torch.xpu.synchronize()
        del zx
        gc.collect()
        if torch.xpu.is_available():
            torch.xpu.synchronize()
            torch.xpu.empty_cache()
        gc.collect()
        print(f"XPU GPU branch warmup (1 cond forward, synced) {time.perf_counter()-tw:.1f}s", flush=True)

    warmup_gpu_branch()
    def trim_working_set(tag):
        if os.name == "nt" and os.environ.get("NPUX_TRIM_WS", "1") != "0":
            import ctypes
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            psapi.EmptyWorkingSet.restype = ctypes.c_int
            ok = psapi.EmptyWorkingSet(k32.GetCurrentProcess())
            print(f"trimmed client working set ({tag}) ok={ok}", flush=True)

    trim_working_set("after-warmup")

    proc = logf = None
    if not args.no_server:
        proc, logf = start_npu_server()

    conn = wait_server_ready(proc) if proc is not None else Client(PIPE, authkey=AUTHKEY)
    if proc is None:
        import multiprocessing.connection as mpc
        msg = conn.recv()
        assert msg[0] == "ready"
    trim_working_set("before-sampling")

    h, w = 240, 135
    npu_records = []
    state = {"step": 0}

    def hook(call_args):
        conds = call_args["conds"]      # [positive, negative]
        x = call_args["input"]          # sampler-space x, xpu tensor
        sigma = call_args["sigma"]      # tensor([sigma_i], device=xpu)
        model_i = call_args["model"]
        mo = call_args["model_options"]
        i = state["step"]
        sig_val = float(sigma.reshape(-1)[0].detach().cpu().item())
        t_val = float(ts[i])
        if i < len(tr_sigmas) and abs(sig_val - float(tr_sigmas[i])) > 2e-2:
            print(f"WARNING step {i}: sigma {sig_val} vs trace {tr_sigmas[i]}", flush=True)
        xc_np = (x.detach().float() / ((sig_val * sig_val + 1.0) ** 0.5)).cpu().numpy().astype(np.float32)
        res = {}

        def worker():
            res["t0"] = time.perf_counter()
            try:
                conn.send((i, xc_np, t_val))
                eps_np, sdt = conn.recv()
                res["eps"] = eps_np
                res["sdt"] = sdt
            except Exception as e:
                res["err"] = repr(e)
            res["t1"] = time.perf_counter()

        t_hook0 = time.perf_counter()
        th = threading.Thread(target=worker)
        th.start()
        t_gpu0 = time.perf_counter()
        out_gpu = comfy.samplers.calc_cond_batch(model_i, [conds[1]], x, sigma, mo)[0]
        if os.environ.get("NPUX_SYNC_GPU") == "1" and torch.xpu.is_available():
            torch.xpu.synchronize()
        t_gpu1 = time.perf_counter()
        print(f"    [step {i}] GPU branch returned in {t_gpu1 - t_gpu0:.2f}s, waiting NPU...", flush=True)
        th.join()
        t_end = time.perf_counter()
        if "err" in res:
            raise RuntimeError(f"NPU client branch failed: {res['err']} (gpu {t_gpu1-t_gpu0:.2f}s wall {t_end-t_hook0:.2f}s)")
        eps_t = torch.from_numpy(res["eps"]).to(device=x.device, dtype=torch.float32)
        den_npu = (x.float() - eps_t * sig_val).to(dtype=out_gpu.dtype)
        rec = {"step": i, "sigma": sig_val, "t": t_val,
               "npu_client_dt": res["t1"] - res["t0"], "npu_compute_dt": res["sdt"],
               "gpu_dt": t_gpu1 - t_gpu0, "wall_dt": t_end - t_hook0,
               "npu_epsmax": float(eps_t.abs().max().cpu()),
               "gpu_denmax": float(out_gpu.abs().max().cpu())}
        npu_records.append(rec)
        print(f"  step {i+1}/{args.steps} sigma {sig_val:7.3f} t {t_val:.0f} "
              f"NPU {rec['npu_compute_dt']:5.2f}s (client {rec['npu_client_dt']:5.2f}s)  "
              f"GPU {rec['gpu_dt']:5.2f}s  wall {rec['wall_dt']:5.2f}s  "
              f"npu_epsmax {rec['npu_epsmax']:.3f} gpu_denmax {rec['gpu_denmax']:.3f}", flush=True)
        state["step"] += 1
        return [den_npu, out_gpu]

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
    print(f"parallel sampling {args.steps} steps done {sample_time:.1f}s", flush=True)

    try:
        conn.send("quit")
    except Exception:
        pass
    try:
        conn.close()
    except Exception:
        pass
    if proc is not None:
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.terminate()
        if logf:
            logf.close()

    out_np = out.detach().float().cpu().numpy().astype(np.float32)
    d = out_np - final_ref
    print(f"latent vs single-GPU final: RMS {np.sqrt((d**2).mean()):.4e}  "
          f"max {np.abs(d).max():.4e}  maxabs {np.abs(out_np).max():.3f}", flush=True)
    np.save(args.save_latent, out_np)
    print("latent saved", args.save_latent, flush=True)

    if npu_records:
        npu_sum = sum(r["npu_compute_dt"] for r in npu_records)
        gpu_sum = sum(r["gpu_dt"] for r in npu_records)
        wall_sum = sum(r["wall_dt"] for r in npu_records)
        print(f"timing: NPU compute sum {npu_sum:.2f}s  GPU sum {gpu_sum:.2f}s  "
              f"hook wall sum {wall_sum:.2f}s  sample total {sample_time:.2f}s "
              f"speedup_vs_191s={191.0/sample_time:.2f}x", flush=True)

    if args.stop_after_sample:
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

    ref_path = ROOT / "artifacts" / "npu_sample_tpl_ref.png"
    if ref_path.exists():
        ref = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.float32)
        g = np.asarray(Image.open(args.out).convert("RGB"), dtype=np.float32)
        mae = float(np.abs(g - ref).mean())
        mse = float(((g - ref) ** 2).mean())
        psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-12))
        print(f"vs single-GPU baseline PNG: MAE {mae:.2f}  PSNR {psnr:.2f} dB", flush=True)


if __name__ == "__main__":
    main()
