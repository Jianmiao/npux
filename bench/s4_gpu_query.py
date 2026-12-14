"""S4：GPU 后端的能力表，用 plugin 自己的 query_model 实测。

不再用手写白名单：`ov.Core().query_model(model, "GPU")` 直接返回 model 里
哪些节点能落在 GPU 上。对每个算子用最小子图问一次，得到一个可复核的表。

子图复用 S2/S3 已经造好的 `bench/ir/qn/*.onnx`（26 个）和 `bench/ir/probe3/*.onnx`（8 个）。
"""
import json
import os
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import openvino as ov
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

SRC = [os.path.join(ROOT, "bench", "ir", "qn"), os.path.join(ROOT, "bench", "ir", "probe3")]
core = ov.Core()
print("devices:", core.available_devices, "|", core.get_property("GPU", "FULL_DEVICE_NAME"))

result, seen = {}, set()
for d in SRC:
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".onnx"):
            continue
        op = fn[:-5]
        if op in seen:
            continue
        seen.add(op)
        path = os.path.join(d, fn)
        rec = {"file": os.path.relpath(path, ROOT)}
        try:
            g = OnnxFrontend().load(path)
            xml, wbin = export_ir(g, weight_dtype="float32")
            m = core.read_model(xml, wbin)
            n_ops = len(m.get_ops())
            qm = core.query_model(m, "GPU")
            # OV 返回 {node_friendly_name: device}，不支持的节点不出现在 dict 里
            supported = [str(k) for k in qm]
            rec.update(ir_ops=n_ops, gpu_nodes=len(supported),
                       query_ok=len(supported) >= n_ops and n_ops > 0)
            if not rec["query_ok"]:
                rec["miss"] = n_ops - len(supported)
        except Exception as e:
            rec.update(query_ok=False, error=f"{type(e).__name__}: {str(e)[:160]}")
        result[op] = rec
        print(f"  {op:<22} {'SUPPORTED' if rec['query_ok'] else 'PARTIAL/NOT'} "
              f"{rec.get('gpu_nodes')}/{rec.get('ir_ops')} {rec.get('error', '')}")

ok = sum(1 for v in result.values() if v["query_ok"])
out = {"total": len(result), "gpu_supported": ok,
       "device": core.get_property("GPU", "FULL_DEVICE_NAME"), "ops": result}
p = os.path.join(ROOT, "bench", "s4_gpu_query.json")
json.dump(out, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\nGPU 支持 {ok}/{len(result)}  saved -> {p}")
