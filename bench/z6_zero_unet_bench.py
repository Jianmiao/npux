"""Z6-2：ZeroSDXLUNet 重复前向 / 任意形状 / 内存基准。

用法：
    .\\.venv\\Scripts\\python.exe bench\\z6_zero_unet_bench.py --mode f16 \\
        --runs 3 --reference --json docs\\z6_zero_unet_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from npux.diffusion.zero_sdxl_unet import ZeroSDXLUNet, _cos, _pad8  # noqa: E402

HYPER_LORA = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras"
              r"\Hyper-SDXL-8steps-lora.safetensors")


def _parse_loras(specs):
    out = []
    for raw in specs or []:
        for part in str(raw).split(","):
            part = part.strip()
            if not part:
                continue
            path, strength = part.rsplit("@", 1)
            out.append((path.strip(), float(strength)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("f16", "f32", "bf16"), default="f16",
                    help="f16/f32 为原生权重存储；bf16 为软件模拟 BF16（FP16 存储 + BF16 舍入语义）")
    bfg = ap.add_mutually_exclusive_group()
    bfg.add_argument("--bf16-activation-rounding", dest="bf16_act",
                     action="store_true", default=None,
                     help="bf16 模式下强制开启逐算子激活 BF16 舍入（默认开启）")
    bfg.add_argument("--no-bf16-activation-rounding", dest="bf16_act",
                     action="store_false",
                     help="bf16 模式仅权重 BF16 舍入，激活保持 f32（快路径 A/B）")
    ap.add_argument("--no-prefetch", action="store_true",
                    help="Z7：f16 流式模式关闭下一块权重转换预取（A/B 基准用）")
    ap.add_argument("--lora", action="append", default=None,
                    help="LoRA path@strength，可逗号分隔或重复；默认 Hyper-SDXL-8steps-lora@0.8")
    ap.add_argument("--no-lora", action="store_true", help="不加载默认 Turbo/Hyper LoRA")
    ap.add_argument("--stage", default="Z7-2")
    ap.add_argument("--attn-chunk-tokens", type=int, default=1024,
                    help="Z8：SpatialTransformer query 分块阈值（0 关闭）")
    ap.add_argument("--spatial", type=int, default=16)
    ap.add_argument("--height", type=int, default=None, help="标准 latent H（默认=spatial）")
    ap.add_argument("--width", type=int, default=None, help="标准 latent W（默认=spatial）")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--json", default=os.path.join(ROOT, "docs", "z6_zero_unet_bench.json"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    import psutil

    proc = psutil.Process()

    def rss_mb():
        return proc.memory_info().rss / (1024 * 1024)

    logs = []
    t_log0 = time.perf_counter()

    def log(m):
        line = f"[{time.perf_counter() - t_log0:7.2f}s] {m}"
        if not args.quiet:
            print(line, flush=True)
        logs.append(line)

    h = int(args.height if args.height is not None else args.spatial)
    w = int(args.width if args.width is not None else args.spatial)
    rng = np.random.default_rng(20261222)
    x = (rng.standard_normal((1,4,h,w)) * 0.5).astype(np.float32)
    temb = (rng.standard_normal((1,1280)) * 0.5).astype(np.float32)
    ctx = (rng.standard_normal((1,77,2048)) * 0.5).astype(np.float32)

    t_all = time.perf_counter()
    loras = [] if args.no_lora else _parse_loras(args.lora)
    if not args.no_lora and not loras:
        loras = [(HYPER_LORA, 0.8)]
    if loras:
        log(f"LoRA: {[(os.path.basename(p), s) for p, s in loras]}")
    log(f"构建 ZeroSDXLUNet mode={args.mode} latent={(h,w)} padded={(w, h)}")
    u = ZeroSDXLUNet(args.ckpt, loras=loras, weight_mode=args.mode,
                     prefetch=not args.no_prefetch,
                     attn_chunk_tokens=int(args.attn_chunk_tokens),
                     bf16_activation_rounding=args.bf16_act, log=log)
    log(f"构造完成 init={time.perf_counter() - t_all:.2f}s rss={rss_mb():.0f}MB")
    st0 = u.stats(include_runtime=False)

    times = []
    run_rss_mb = []
    outs = []
    try:
        for i in range(max(1, int(args.runs))):
            t0 = time.perf_counter()
            y = u.forward(x, temb, ctx)
            dt = time.perf_counter() - t0
            times.append(round(dt, 4))
            run_rss_mb.append(round(rss_mb(), 1))
            outs.append(y.copy())
            st = u.stats(include_runtime=True)
            zr = st.get("zero_runtime") or {}
            log(
                f"run {i + 1}/{args.runs}: {dt:.3f}s out={tuple(y.shape)} "
                f"finite={bool(np.isfinite(y).all())} "
                f"rss={rss_mb():.0f}MB kernel_calls={zr.get('kernel_calls')} "
                f"plans={st['plans_built']} hits={st['plan_cache_hits']} "
                f"prelayout={st.get('prelayout_linear')}/{st.get('prelayout_conv')} "
                f"prefetch={not args.no_prefetch}"
            )
        y0 = outs[0]
        repeat_maxabs = (
            float(max(np.abs(y0 - o).max() for o in outs[1:]))
            if len(outs) > 1 else 0.0
        )
        st_end = u.stats(include_runtime=True)
        zr = st_end.get("zero_runtime") or {}
        _zr_raw = getattr(u, "_zr", None)
        _zg = getattr(_zr_raw, "_graphs", {}) if _zr_raw is not None else {}
        zr_extra = {
            "graphs_evicted": int(zr.get("graphs_evicted", 0) or 0),
            "graph_bytes_total": int(getattr(_zr_raw, "_graph_bytes_total", 0)),
            "static_feed_hits": int(sum(
                getattr(g, "_static_feed_hits", 0) for g, _ in _zg.values())),
            "static_feed_bytes": int(sum(
                getattr(g, "_static_feed_bytes", 0) for g, _ in _zg.values())),
        }
        ref_cos = None
        ref_maxabs = None
        ref_s = None
        if args.reference:
            t0 = time.perf_counter()
            ref = u.reference_forward(x, temb, ctx)
            ref_s = round(time.perf_counter() - t0, 3)
            ref_cos = _cos(y0, ref)
            ref_maxabs = float(np.abs(y0 - ref).max())
            log(f"reference: {ref_s}s cos={ref_cos:.9f} maxabs={ref_maxabs:.4g}")

        mi = proc.memory_info()
        peak_wset_mb = round(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024), 1)
        peak_private_mb = round(getattr(mi, "private", 0) / (1024 * 1024), 1)
        result = {
            "stage": args.stage,
            "title": "ZeroSDXLUNet 重复前向（计划缓存 + 权重流式/预排版）基准",
            "model": "SDXL UNet (80 zero-compiled chunks)",
            "checkpoint": u.ckpt_path,
            "weight_mode": args.mode,
            "weight_storage": (
                "float16" if args.mode == "f16" else
                ("float16+f32_fallback" if args.mode == "bf16" else "float32")),
            "bf16_software_simulated": bool(args.mode == "bf16"),
            "bf16_activation_rounding": bool(
                st_end.get("bf16_activation_rounding", False)),
            "bf16_f32_fallback_tensors": list(
                st_end.get("bf16_f32_fallback_tensors", ())),
            "loras": [[os.path.basename(p), float(s)] for p, s in loras],
            "prefetch": not args.no_prefetch,
            "attn_chunk_tokens": int(args.attn_chunk_tokens),
            "latent_shape": [1, 4, h, w],
            "internal_padded_shape": [1, 4, _pad8(w), _pad8(h)],
            "temb_shape": [1, 1280],
            "context_shape": [1, 77, 2048],
            "runs": len(times),
            "run_times_s": times,
            "run_rss_mb": run_rss_mb,
            "first_run_s": times[0],
            "steady_run_s": times[-1],
            "repeat_maxabs": repeat_maxabs,
            "reference_forward_s": ref_s,
            "reference_cos": ref_cos,
            "reference_maxabs": ref_maxabs,
            "plans_built": st_end["plans_built"],
            "plan_cache_hits": st_end["plan_cache_hits"],
            "plans": st_end["plans"],
            "chunks_built": st_end["chunks_built"],
            "build_s": st_end["last_build_s"],
            "total_build_s": round(st_end["total_build_s"], 3),
            "stored_weight_tensors": st_end["stored_weight_tensors"],
            "stored_weight_bytes": st_end["stored_weight_bytes"],
            "prelayout_linear": st_end.get("prelayout_linear", 0),
            "prelayout_conv": st_end.get("prelayout_conv", 0),
            "prelayout_bytes": st_end.get("prelayout_bytes", 0),
            "prelayout_s": st_end.get("prelayout_s", 0.0),
            "prelayout_conflicts": st_end.get("prelayout_conflicts", []),
            "f16_layouts_count": len(st_end.get("f16_layouts") or {}),
            "compile_calls": 0,
            "vcl_loaded": bool(st_end["vcl_loaded"]),
            "compiler_backend_loaded": bool(st_end["compiler_backend_loaded"]),
            "zero_runtime": {
                "kernel_calls": int(zr.get("kernel_calls", 0)),
                "kernel_calls_per_run": round(
                    int(zr.get("kernel_calls", 0)) / max(1, len(times)), 1),
                "graphs_loaded": int(zr.get("graphs_loaded", 0)),
                "load_seconds": round(float(zr.get("load_seconds", 0.0)), 4),
                "compile_calls": int(zr.get("compile_calls", 0) or 0),
                **zr_extra,
            },
            "rss_mb_after": round(rss_mb(), 1),
            "peak_wset_mb": peak_wset_mb,
            "peak_private_mb": peak_private_mb,
            "total_wall_s": round(time.perf_counter() - t_all, 3),
            "log_tail": logs[-12:],
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(
            f"Z6 BENCH mode={args.mode} shape={(h,w)} runs={times} "
            f"repeat_maxabs={repeat_maxabs:.4g} ref_cos={ref_cos} "
            f"ref_maxabs={ref_maxabs} peak_wset={peak_wset_mb:.0f}MB "
            f"rss_after={rss_mb():.0f}MB -> {args.json}",
            flush=True,
        )
    finally:
        u.close()


if __name__ == "__main__":
    main()