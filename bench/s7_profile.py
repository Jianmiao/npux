"""S7-1 GPU 逐算子 profile：找出真的热点，决定先换哪个。

用 OV 的 PERF_COUNT 拿每层耗时（`get_profiling_info()`），按 node_type 聚合。
不用我们的分段标定，因为那是段级、粗，且分段的固定开销会淹没真实占比。

输出 bench/s7_profile.json。
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import openvino as ov

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

MODELS = ["resnet18.onnx", "mobilenetv2.onnx", "bert-base.onnx",
          "whisper-tiny-encoder.onnx", "qwen2.5-0.5b-prefill.onnx"]

core = ov.Core()
core.set_property("GPU", {"PERF_COUNT": True})
rng = np.random.default_rng(31)
rep = {}

for fname in MODELS:
    tag = fname.replace(".onnx", "")
    g = OnnxFrontend().load(os.path.join(ROOT, "models", fname)).fold_identity()
    xml, wts = export_ir(g)
    model = core.read_model(xml, wts)
    cm = core.compile_model(model, "GPU")
    ir = cm.create_infer_request()

    x = rng.standard_normal(g.inputs[0].shape).astype(np.float32)
    for _ in range(3):
        ir.infer({0: x})
    rounds = []
    for _ in range(5):
        ir.infer({0: x})
        # real_time 是 timedelta；node_type 是 OV 自己的类型名，比反查我们的 IR 更准
        rounds.append([(d.node_type, d.real_time.total_seconds() * 1e6) for d in
                       ir.get_profiling_info()])

    rounds.sort(key=lambda r: sum(t for _, t in r))
    med = rounds[len(rounds) // 2]

    by_type = defaultdict(lambda: [0.0, 0])
    for t, us in med:
        by_type[t][0] += us
        by_type[t][1] += 1

    total = sum(v[0] for v in by_type.values())
    rows = sorted(({"type": t, "us": round(v[0], 1), "count": v[1],
                    "pct": round(v[0] / total * 100, 1)} for t, v in by_type.items()),
                  key=lambda r: -r["us"])
    rep[tag] = {"nodes": len(g), "layers_profiled": len(med),
                "total_us": round(total, 1), "by_type": rows}
    print(f"\n{tag}  总 {total:.0f} us / {len(med)} 层")
    for r in rows[:6]:
        print(f"   {r['type']:<22} {r['us']:9.1f} us  {r['pct']:5.1f}%  ×{r['count']}")

p = os.path.join(ROOT, "bench", "s7_profile.json")
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nsaved ->", p)
