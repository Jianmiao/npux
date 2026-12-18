"""G1 验收：SDXL 23 段（含 middle_block 与全部 up/output 段）整条 UNet 走 NPU。

用真实 checkpoint + 136x240 动态索引，经 ``SDXLThinRuntime``（通用 WeightPack +
SegmentGraph 薄适配）跑完整条 UNet，并与旧 ``DynamicUNetRuntime.run`` 逐值对拍，
确认 skip 接线 / middle_block / up 路径全部在 NPU 上执行。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from npux.diffusion.dyn_runtime import DynamicUNetRuntime  # noqa: E402
from npux.dynamic.sdxl_thin import SDXLThinRuntime  # noqa: E402

CKPT = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors"
INDEX = str(ROOT / "artifacts" / "blobs" / "136x240_dyn" / "index.json")
PACK = str(ROOT / "artifacts" / "blobs" / "136x240_dyn" / "pack.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--pack", default=PACK)
    ap.add_argument("--skip-legacy", action="store_true", help="只跑薄适配整图，不跑旧 rt.run 对拍")
    args = ap.parse_args()

    rng = np.random.default_rng(20261218)
    x = (rng.standard_normal((1, 4, 136, 240)) * 0.1).astype(np.float32)
    ctx = (rng.standard_normal((1, 77, 2048)) * 0.1).astype(np.float32)
    emb = (rng.standard_normal((1, 1280)) * 0.1).astype(np.float32)

    t0 = time.perf_counter()
    rt = DynamicUNetRuntime(args.ckpt, args.index, log=lambda m: print(m), keep_heavy=True,
                            prefetch=False)
    print(f"runtime load {time.perf_counter() - t0:.1f}s")
    thin = SDXLThinRuntime.from_pack(args.pack, runtime=rt)
    print("thin info:", thin.info())

    rec = []
    t1 = time.perf_counter()
    out_thin = thin.run(x, 0.0, ctx=ctx, emb=emb, record=rec)
    t_thin = time.perf_counter() - t1
    print(f"thin full UNet {t_thin:.2f}s segs={len(rec)} devices={sorted({r['device'] for r in rec})}")
    print("order:", ",".join(r["segment"] for r in rec))
    print("finite:", bool(np.all(np.isfinite(out_thin))), "maxabs:", float(np.abs(out_thin).max()))

    result = {
        "thin_s": t_thin,
        "segments": len(rec),
        "devices": sorted({r["device"] for r in rec}),
        "order": [r["segment"] for r in rec],
        "finite": bool(np.all(np.isfinite(out_thin))),
        "maxabs": float(np.abs(out_thin).max()),
    }
    if not args.skip_legacy:
        t2 = time.perf_counter()
        out_old = rt.run(x, 0.0, ctx=ctx, emb=emb)
        t_old = time.perf_counter() - t2
        d = float(np.max(np.abs(out_thin - out_old)))
        a = out_thin.astype(np.float64).ravel()
        b = out_old.astype(np.float64).ravel()
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        print(f"legacy rt.run {t_old:.2f}s  diff maxabs={d:.3e} cos={cos:.9f}")
        result.update({"legacy_s": t_old, "diff_maxabs": d, "cos": cos})

    out_path = ROOT / "artifacts" / "layout" / "_sdxl_whole_unet_npu_g1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_path)
    rt.close()


if __name__ == "__main__":
    main()