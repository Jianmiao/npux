"""NPU 分支逐段耗时剖析：profile DynamicUNetRuntime.run 的 23 段。

用法（ComfyUI python，确保先构造 NPU runtime 再碰 torch/xpu）：
  python bench/profile_npu_segments.py
  python bench/profile_npu_segments.py --keep-heavy
输出 JSON 到 artifacts/dynamic/results/npu_segment_profile.json。
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\Intel NPU推理后端自建")
CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
INDEX = str(ROOT / "artifacts" / "blobs" / "136x240_dyn" / "index.json")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"


def load_trace():
    raw = (ROOT / "artifacts" / "layout" / "_sample_trace_lora.b64").read_text(encoding="utf-8").strip()
    return base64.b64decode(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-heavy", action="store_true", help="所有重图常驻（多占驱动 workspace）")
    ap.add_argument("--keep-segs", default="", help="逗号分隔要常驻的段名")
    ap.add_argument("--runs", type=int, default=2, help="测量运行次数（第 1 次含冷启动）")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "dynamic" / "results" / "npu_segment_profile.json"))
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch

    from npux.diffusion.dyn_runtime import DynamicUNetRuntime
    from npux.diffusion.unet import LabelEmb, TimestepEmb
    from safetensors import safe_open

    keep_segs = [s.strip() for s in args.keep_segs.split(",") if s.strip()]
    print(f"[profile] constructing runtime keep_heavy={args.keep_heavy} keep_segs={keep_segs}", flush=True)
    t0 = time.perf_counter()
    rt = DynamicUNetRuntime(
        CKPT, INDEX, loras=[(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)],
        log=print, load_graphs=False, keep_heavy=args.keep_heavy, keep_segs=keep_segs,
        transpose=True,
    )
    rt.load(with_graphs=True)
    n_pre = 0
    for _nm, net in rt.nets.items():
        if net is None:
            continue
        net._ensure_pipeline()
        net._exec_list()
        n_pre += 1
    print(f"[profile] runtime ready {time.perf_counter()-t0:.1f}s "
          f"pool_fill={rt.pool_fill_time:.2f}s graph_load={rt.graph_load_time:.2f}s "
          f"resident={n_pre}", flush=True)

    z = np.load(io.BytesIO(load_trace()))
    x = z["xs"][0].astype(np.float32)
    t_val = float(z["t"][0])
    ctx = z["ctx_pos"].astype(np.float32)
    y = z["y_pos"].astype(np.float32)
    te, le = TimestepEmb(), LabelEmb()
    with safe_open(CKPT, framework="pt") as f:
        g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()
        te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
        te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
        le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
        le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")
    te.eval(); le.eval()
    xt = torch.from_numpy(np.ascontiguousarray(x))
    xt_t = xt.transpose(-1, -2)
    th, tw = xt_t.shape[-2], xt_t.shape[-1]
    ph, pw = (th + 7) // 8 * 8, (tw + 7) // 8 * 8
    xp = torch.nn.functional.pad(xt_t, (0, pw - tw, 0, ph - th)).contiguous().numpy()
    with torch.no_grad():
        emb_np = (te(torch.tensor([t_val])) + le(torch.from_numpy(y))).detach().float().numpy().astype(np.float32)

    heavy = sorted(k for k, v in rt._heavy.items() if v)
    shared = {gid: {"members": grp["members"], "last": grp["last"]} for gid, grp in rt._shared.items()}
    print(f"[profile] heavy={len(heavy)} {heavy}", flush=True)
    print(f"[profile] shared={shared}", flush=True)

    records_per_run = []
    total_per_run = []
    orig_call = rt.call

    for run_i in range(max(1, args.runs)):
        rec = []

        def timed_call(name, _rec=rec, **kw):
            tc0 = time.perf_counter()
            try:
                return orig_call(name, **kw)
            finally:
                _rec.append({"name": name, "dt": round(time.perf_counter() - tc0, 5)})

        rt.call = timed_call
        tr = time.perf_counter()
        out = rt.run(xp, 0.0, ctx, emb=emb_np)
        dt = time.perf_counter() - tr
        rt.call = orig_call
        total_per_run.append(round(dt, 4))
        records_per_run.append(rec)
        print(f"[profile] run {run_i}: total={dt:.3f}s segs={len(rec)} "
              f"sum_call={sum(r['dt'] for r in rec):.3f}s", flush=True)

    kinds = {s["name"]: s["kind"] for s in rt.index["segments"]}
    seg0 = records_per_run[0]
    segN = records_per_run[-1]
    print("\n=== steady-state segment timings (last run, sorted desc) ===", flush=True)
    print(f"{'segment':16s} {'kind':8s} {'dt_s':>8s} {'share':>7s}  flags", flush=True)
    total = total_per_run[-1]
    for r in sorted(segN, key=lambda r: -r["dt"]):
        flags = []
        if rt._heavy.get(r["name"]): flags.append("heavy")
        if r["name"] in rt._seg_group: flags.append(f"shared:{rt._seg_group[r['name']]}")
        print(f"{r['name']:16s} {kinds.get(r['name'],'?'):8s} {r['dt']:8.3f} "
              f"{100*r['dt']/total:6.1f}%  {','.join(flags)}", flush=True)

    print("\n=== first run (cold/lazy) segment timings sorted desc ===", flush=True)
    for r in sorted(seg0, key=lambda r: -r["dt"])[:10]:
        print(f"{r['name']:16s} {kinds.get(r['name'],'?'):8s} {r['dt']:8.3f}", flush=True)

    res = {
        "keep_heavy": bool(args.keep_heavy),
        "keep_segs": keep_segs,
        "transpose": True,
        "pool_fill_s": round(rt.pool_fill_time, 2),
        "graph_load_s": round(rt.graph_load_time, 2),
        "resident_prewarm": n_pre,
        "heavy_segments": heavy,
        "shared_groups": shared,
        "runs": [
            {"total_s": total_per_run[i],
             "sum_call_s": round(sum(r["dt"] for r in records_per_run[i]), 4),
             "segments": records_per_run[i],
             "segments_by_name": {r["name"]: r["dt"] for r in records_per_run[i]}}
            for i in range(len(records_per_run))
        ],
        "out_shape": list(out.shape),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote", args.out, flush=True)


if __name__ == "__main__":
    main()