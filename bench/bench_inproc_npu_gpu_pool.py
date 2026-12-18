"""进程内共享 DRAM 原始权重池验收（ComfyUI python_embeded / torch XPU）。

顺序关键：先构造 DynamicModelRuntime（NPU zeMemAllocHost 池，零拷贝绑定），
再触发 torch XPU；随后 GPU 侧通过 XpuWeightStager 从同一块池的 numpy 视图
分块/整块 staging 到 XPU scratch，NPU 与 GPU 读到同一份 DRAM 原始权重。

运行：
  D:\\ComfyUI_windows_portable_intel\\python_embeded\\python.exe -u bench\\bench_inproc_npu_gpu_pool.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from npux.dynamic import DynamicModelRuntime, XpuWeightStager


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"E:\Intel NPU推理后端自建\artifacts\dynamic\mobilenetv2\manifest.json")
    ap.add_argument("--out-json", default=r"E:\Intel NPU推理后端自建\artifacts\dynamic\results\inproc_npu_gpu_pool.json")
    args = ap.parse_args()

    manifest_path = os.path.abspath(args.manifest)
    # 先建 NPU runtime（必须在任何 torch.xpu 调用之前）
    t0 = time.perf_counter()
    rt = DynamicModelRuntime(manifest_path, log=print)
    init_s = time.perf_counter() - t0
    xpu_ok = torch.xpu.is_available()
    res = {
        "manifest": manifest_path,
        "init_s": round(init_s, 4),
        "xpu_available": bool(xpu_ok),
        "xpu_device": torch.xpu.get_device_name(0) if xpu_ok else None,
        "pool_ptr": hex(rt.pool_address),
    }
    try:
        stager = XpuWeightStager(rt, device="xpu", scratch_mb=64)
        in_name = rt.manifest["segments"][0]["inputs"][0]["name"]
        rng = np.random.default_rng(123)
        x = (rng.standard_normal((1, 3, 224, 224)) * 0.5).astype(np.float32)
        y_npu = np.asarray(rt.run(**{in_name: x}), dtype=np.float32)

        # 1) XPU staging 数值逐元素一致（直接取池内权重视图）
        wname = "classifier.1.weight"
        view = rt.weight_view(wname)
        t1 = time.perf_counter()
        w_xpu = stager.stage_to_tensor(wname)
        torch.xpu.synchronize()
        stage_s = time.perf_counter() - t1
        back = w_xpu.cpu().numpy()
        res["stage_classifier"] = {
            "name": wname, "shape": list(view.shape), "nbytes": int(view.nbytes),
            "stage_s": stage_s, "exact": bool(np.array_equal(back, view)),
            "view_addr": hex(view.ctypes.data),
        }
        # 2) scratch staging + 用 stage 出来的 4D conv 权重跑 XPU 卷积，对拍 CPU
        conv_w = next(w for w in rt.manifest["segments"][0]["weights"] if len(w["shape"]) == 4)
        cv = rt.weight_view(conv_w["name"])
        cw_xpu = stager.stage_into_scratch(conv_w["name"])
        xc = torch.randn(1, cv.shape[1], 16, 16, dtype=torch.float16)
        yx = F.conv2d(xc.to("xpu"), cw_xpu, padding=1).cpu().float()
        yc = F.conv2d(xc.float(), torch.from_numpy(cv).float(), padding=1).float()
        diff = float((yx - yc).abs().max().item())
        res["scratch_conv"] = {"name": conv_w["name"], "shape": list(cv.shape),
                               "max_abs_vs_cpu": diff, "ok": diff <= 0.05}
        # 3) 池内原位热更新：NPU 与 GPU 同时看到新值
        v0 = view.copy()
        rt.set_weight(wname, np.zeros_like(v0, dtype=np.float32))
        y_npu_zero = np.asarray(rt.run(**{in_name: x}), dtype=np.float32)
        wz = stager.stage_into_scratch(wname)
        torch.xpu.synchronize()
        res["hot_update"] = {
            "npu_output_changed": bool(not np.allclose(y_npu, y_npu_zero, rtol=0, atol=0)),
            "npu_out_absmax_before": float(np.abs(y_npu).max()),
            "npu_out_absmax_after": float(np.abs(y_npu_zero).max()),
            "gpu_view_all_zero": bool(torch.all(wz == 0).item()),
        }
        # 4) 恢复权重并复核 NPU 输出回到原值
        rt.set_weight(wname, v0)
        y_restore = np.asarray(rt.run(**{in_name: x}), dtype=np.float32)
        res["restore_exact"] = bool(np.array_equal(y_npu, y_restore))
        res["stats"] = rt.stats()
    finally:
        rt.close()
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()