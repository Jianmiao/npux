"""G4 实测：NPU 与 GPU(XPU) 共用同一块原生权重池。

在 ComfyUI python_embeded（带 torch.xpu）里运行：先建 DynamicModelRuntime
（zeMemAllocHost 共享池，权重从原始 GGUF 直接灌入），再由 GPU 经 XpuWeightStager
从同一池指针 staging 到 XPU 执行同一 MatMul，与 NPU 输出对拍。

运行：
  D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe -u bench\\g4_shared_pool_gpu.py \
      --manifest artifacts\\g4\\gguf_llm_tile_mount\\manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from npux.dynamic import DynamicModelRuntime, XpuWeightStager  # noqa: E402


def cos(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "artifacts", "g4", "gguf_llm_tile_mount", "manifest.json"))
    ap.add_argument("--out-json", default=os.path.join(ROOT, "artifacts", "g4", "shared_pool_gpu.json"))
    args = ap.parse_args()

    manifest_path = os.path.abspath(args.manifest)
    t0 = time.perf_counter()
    rt = DynamicModelRuntime(manifest_path, log=lambda _s: None)
    init_s = time.perf_counter() - t0
    res = {
        "manifest": manifest_path,
        "init_s": round(init_s, 3),
        "pool_ptr": hex(rt.pool_address),
        "pool_bytes": int(rt.pool_bytes),
        "native_stats": dict(rt.native_stats),
    }
    try:
        import torch
        xpu_ok = bool(torch.xpu.is_available())
        res["xpu_available"] = xpu_ok
        if not xpu_ok:
            raise RuntimeError("torch.xpu 不可用")
        res["xpu_device"] = torch.xpu.get_device_name(0)

        rng = np.random.default_rng(2026)
        x = (rng.standard_normal((1, 2560)) * 0.1).astype(np.float32)
        y_npu = np.asarray(rt.run(x=x), dtype=np.float32)

        seg = rt.manifest["segments"][0]
        w_norm = next(w for w in seg["weights"] if w["name"] == "w_norm")
        w_gate = next(w for w in seg["weights"] if w["name"] == "w_gate")
        v_norm = rt.weight_view("w_norm")
        v_gate = rt.weight_view("w_gate")
        res["weight_views"] = {
            "w_norm": {
                "addr": hex(v_norm.ctypes.data),
                "offset": int(w_norm["offset"]),
                "ptr_equals_pool_plus_offset": bool(v_norm.ctypes.data == rt.pool_address + int(w_norm["offset"])),
                "nbytes": int(v_norm.nbytes), "dtype": str(v_norm.dtype), "shape": list(v_norm.shape),
            },
            "w_gate": {
                "addr": hex(v_gate.ctypes.data),
                "offset": int(w_gate["offset"]),
                "ptr_equals_pool_plus_offset": bool(v_gate.ctypes.data == rt.pool_address + int(w_gate["offset"])),
                "nbytes": int(v_gate.nbytes), "dtype": str(v_gate.dtype), "shape": list(v_gate.shape),
            },
        }

        stager = XpuWeightStager(rt, device="xpu", scratch_mb=80)
        t1 = time.perf_counter()
        norm_x = stager.stage_to_tensor("w_norm")
        gate_x = stager.stage_into_scratch("w_gate")
        torch.xpu.synchronize()
        stage_s = time.perf_counter() - t1
        res["stage_s"] = round(stage_s, 4)
        res["stage_exact"] = {
            "w_norm": bool(np.array_equal(norm_x.cpu().numpy(), v_norm)),
            "w_gate": bool(np.array_equal(gate_x.cpu().numpy(), v_gate)),
        }

        # GPU(XPU) 用同一份池里 staging 出的权重算同一条 MatMul
        t2 = time.perf_counter()
        xx = torch.from_numpy(x.astype(np.float16)).to("xpu")
        xn = (xx * norm_x).to(torch.float16)
        y_gpu = (xn @ gate_x).cpu().float().numpy()
        torch.xpu.synchronize()
        gpu_s = time.perf_counter() - t2

        res.update({
            "gpu_run_s": round(gpu_s, 4),
            "gpu_out_shape": list(y_gpu.shape),
            "npu_gpu_maxabs": float(np.max(np.abs(y_npu - y_gpu))),
            "npu_gpu_cos": cos(y_npu, y_gpu),
            "npu_out_absmax": float(np.max(np.abs(y_npu))),
            "gpu_out_absmax": float(np.max(np.abs(y_gpu))),
            "shared_weights_exact": bool(all(res["weight_views"][k]["ptr_equals_pool_plus_offset"]
                                             for k in ("w_norm", "w_gate"))),
        })
    finally:
        rt.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()