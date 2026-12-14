"""P0-4：冻结回归基线（五模型 × 三端）。

做的事：
  1. CPU 结果当参考（与 numpy 实现同源，cos=1）
  2. 逐设备编译 + 运行，算 cos 与中位延迟
  3. 用 harness 的同轮交错纪律计时（剔除首轮、取中位数、标双峰）
  4. 写 bench/baseline.json，供 regression.py 对比

用法：
    python bench/p0_baseline.py                # 全部五个模型
    python bench/p0_baseline.py resnet18       # 单个
    python bench/p0_baseline.py --out bench/baseline.json
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from npuforge.engine import Engine
from bench.harness import compare
from npuforge.frontend.onnx_frontend import OnnxFrontend

MODELS = ["resnet18", "mobilenetv2", "bert-base", "whisper-tiny-encoder",
          "qwen2.5-0.5b-prefill"]
DEVS = ["cpu", "npu", "gpu"]


def _feeds(g):
    rng = np.random.default_rng(0)
    out = {}
    for t in g.inputs:
        dt = np.float16 if "16" in str(g.dtype_of(t.name)) else np.float32
        out[t.name] = rng.random(g.shape_of(t.name)).astype(dt)
    return out


def _cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    d = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d else 1.0


def run_one(name, reps=9):
    path = f"models/{name}.onnx"
    g = OnnxFrontend().load(path)
    feeds = _feeds(g)

    eng_cpu = Engine(enable=("cpu",))
    ref = eng_cpu.run(g, feeds)

    res = {"model": name, "inputs": {k: list(v.shape) for k, v in feeds.items()},
           "devices": {}}

    engines, recs = {}, {}
    for dev in DEVS:
        rec = {"ok": False}
        try:
            eng = Engine(enable=(dev,))
            t0 = time.perf_counter()
            eng.compile(g)
            rec["compile_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
            out = eng.run(g, feeds)
            key = list(ref)[0]
            rec["cos"] = round(_cos(ref[key], out[key]), 8)
            engines[dev] = eng
            rec["ok"] = True
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
        recs[dev] = rec

    # 三端同轮交错计时——这是 P7 的纪律，各跑各的会被负载漂移带偏
    if engines:
        t = compare({d: (lambda e=e: e.run(g, feeds)) for d, e in engines.items()}, reps=9)
        for d, r in t["results"].items():
            recs[d].update(median_ms=r["median_ms"], min_ms=r["min_ms"],
                           max_ms=r["max_ms"], bimodal=r["bimodal"],
                           ratio_vs_best=r["ratio_vs_best"])
    for dev in DEVS:
        rec = recs[dev]
        res["devices"][dev] = rec
        tag = "ok" if rec["ok"] else "FAIL"
        print(f"  {name:24s} {dev:3s} {tag:4s} "
              f"{rec.get('median_ms', '-')!s:>8} ms  cos={rec.get('cos', '-')}")
    return res


def main(argv):
    out = "bench/baseline.json"
    models = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--out":
            out = argv[i + 1]
            i += 2
            continue
        if not a.startswith("--"):
            models.append(a)
        i += 1
    models = models or MODELS
    data = {"models": {}, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    for m in models:
        print(f"[{m}]")
        data["models"][m] = run_one(m)
    json.dump(data, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n已写 {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
