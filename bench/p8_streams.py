"""P8-1：NPU 多流吞吐与 NPU+CPU 混合流。

测法：所有流同时开跑固定时长，统计总完成次数；用 Barrier 对齐起跑，
避免线程启动时间差摊进吞吐。每个配置先各跑一次预热。

用法：
    python bench/p8_streams.py --seconds 2
    python bench/p8_streams.py --models resnet18 --seconds 3
"""
import argparse
import json
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import npuforge as nf  # noqa: E402

MODELS = {
    "resnet18": ("models/resnet18.onnx", "input", [1, 3, 224, 224]),
    "mobilenetv2": ("models/mobilenetv2.onnx", "input", [1, 3, 224, 224]),
    "bert-base": ("models/bert-base.onnx", "hidden", [1, 128, 768]),
    "whisper-tiny-encoder": ("models/whisper-tiny-encoder.onnx", "hidden", [1, 1500, 384]),
    "qwen2.5-0.5b-prefill": ("models/qwen2.5-0.5b-prefill.onnx", "hidden", [1, 128, 896]),
}


def throughput(models, feed, seconds):
    k = len(models)
    counts = [0] * k
    errs = []
    barrier = threading.Barrier(k + 1)

    def worker(i, m):
        try:
            barrier.wait()
            stop = time.perf_counter() + seconds
            n = 0
            while time.perf_counter() < stop:
                m.run(feed)
                n += 1
            counts[i] = n
        except BaseException as e:  # noqa: BLE001
            errs.append(e)
            try:
                barrier.wait()
            except Exception:  # noqa: BLE001
                pass

    ths = [threading.Thread(target=worker, args=(i, m)) for i, m in enumerate(models)]
    for t in ths:
        t.start()
    t0 = time.perf_counter()
    barrier.wait()
    for t in ths:
        t.join()
    dur = time.perf_counter() - t0
    if errs:
        raise errs[0]
    return {"ips": round(sum(counts) / dur, 1), "counts": counts, "sec": round(dur, 3)}


def build(path, feed, streams):
    """streams: [(device, count), ...]"""
    ms = []
    devs = []
    for dev, n in streams:
        for _ in range(n):
            m = nf.load(os.path.join(ROOT, path), device=dev)
            m.run(feed)
            ms.append(m)
            devs.append(dev)
    return ms, devs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "p8_streams.json"))
    args = ap.parse_args()

    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "seconds": args.seconds, "models": {}}

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        path, iname, shp = MODELS[name]
        feed = {iname: np.random.default_rng(3).standard_normal(shp).astype(np.float32)}
        print(f"\n=== {name} {shp} ===", flush=True)
        entry = {"shape": shp, "configs": {}}

        for k in (1, 2, 4):
            ms, devs = build(path, feed, [("npu", k)])
            r = throughput(ms, feed, args.seconds)
            r.update({"devices": devs, "streams": k})
            entry["configs"][f"npu{k}"] = r
            print(f"  npu×{k}  {r['ips']:8.1f} ips  counts={r['counts']}", flush=True)
            for m in ms:
                m.close()

        # 混合：2 条 NPU + 4 条 CPU（CPU 4 流是本机吞吐峰值）
        ms, devs = build(path, feed, [("npu", 2), ("cpu", 4)])
        r = throughput(ms, feed, args.seconds)
        r.update({"devices": devs, "streams": len(devs)})
        entry["configs"]["npu2+cpu4"] = r
        print(f"  npu2+cpu4 {r['ips']:8.1f} ips  counts={r['counts']}", flush=True)
        for m in ms:
            m.close()

        base = entry["configs"]["npu1"]["ips"]
        best_npu = max(entry["configs"][f"npu{k}"]["ips"] for k in (1, 2, 4))
        for key, c in entry["configs"].items():
            c["speedup_vs_npu1"] = round(c["ips"] / base, 3)
            c["ratio_vs_best_npu"] = round(c["ips"] / best_npu, 3)
        entry["best_npu_ips"] = best_npu
        print(f"  best npu {best_npu:.1f} ips; hybrid vs npu1 "
              f"{entry['configs']['npu2+cpu4']['speedup_vs_npu1']:.3f}×; "
              f"vs best npu {entry['configs']['npu2+cpu4']['ratio_vs_best_npu']:.3f}×", flush=True)

        report["models"][name] = entry

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
