"""用官方 QueryNetwork 替代「编译一次才知道支不支持」。

`vcl.query_network()` 是 S2 挖出来的真 API：3 参数 `(compiler, &desc, &handle)`，
IR 已经在 desc 里。它不编译、不出 blob，直接回答「这张图里哪些层能落在 NPU 上」。

对每个算子截最小子图（只有 1 个计算层），QueryNetwork 返回非空即支持。
同时与 s2_op_capability.json（真编译结论）逐项对照，两个口径必须一致。
"""
import json
import os
import sys

import numpy as np
import onnx
import onnx.utils

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge import vcl
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

MODELS = ["resnet18.onnx", "mobilenetv2.onnx", "bert-base.onnx",
          "whisper-tiny-encoder.onnx", "qwen2.5-0.5b-prefill.onnx"]
TMP = os.path.join(ROOT, "bench", "ir", "qn")
os.makedirs(TMP, exist_ok=True)

inventory = json.load(open(os.path.join(ROOT, "bench", "s2_op_inventory.json"), encoding="utf-8"))
all_ops = sorted(inventory["union"].keys())
print("待查询算子:", len(all_ops))

samples = {}
for fname in MODELS:
    m = onnx.load(os.path.join(ROOT, "models", fname))
    for i, n in enumerate(m.graph.node):
        if n.op_type in all_ops and n.op_type not in samples:
            samples[n.op_type] = (fname, i)


def build_minimal(op_type, path):
    from onnx import TensorProto, helper

    specs = {
        "Gather": (("x", [8, 4]), ("idx", TensorProto.INT64, [2], [1, 3]),
                   "y", [2, 4], dict(axis=0)),
        "Squeeze": (("x", [1, 4, 1, 8]), ("ax", TensorProto.INT64, [2], [0, 2]),
                    "y", [4, 8], {}),
        "Unsqueeze": (("x", [4, 8]), ("ax", TensorProto.INT64, [1], [1]),
                      "y", [4, 1, 8], {}),
    }
    if op_type not in specs:
        return False
    (xn, xshape), (cname, ctype, cshape, cval), yn, yshape, kw = specs[op_type]
    x = helper.make_tensor_value_info(xn, TensorProto.FLOAT, xshape)
    y = helper.make_tensor_value_info(yn, TensorProto.FLOAT, yshape)
    t = helper.make_tensor(cname, ctype, cshape, np.array(cval, np.int64))
    node = helper.make_node(op_type, [xn, cname], [yn], **kw)
    graph = helper.make_graph([node], op_type, [x], [y], [t])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.save(model, path)
    return True


comp = vcl.Compiler()
result = {}
for op_type in all_ops:
    if op_type not in samples:
        result[op_type] = {"query_ok": False, "reason": "no_sample"}
        print(f"  {op_type:<20} NO SAMPLE")
        continue
    fname, idx = samples[op_type]
    src = os.path.join(ROOT, "models", fname)
    m = onnx.load(src)
    node = m.graph.node[idx]
    out = node.output[0]
    sub = os.path.join(TMP, f"{op_type}.onnx")
    rec = {"model": fname, "node": idx}
    try:
        onnx.utils.extract_model(src, sub, [m.graph.input[0].name], [out])
    except Exception:
        if build_minimal(op_type, sub):
            rec = {"model": "minimal", "node": op_type}
        else:
            result[op_type] = {**rec, "query_ok": False, "reason": "extract_fail"}
            print(f"  {op_type:<20} EXTRACT FAIL")
            continue
    try:
        g = OnnxFrontend().load(sub)
        if not g.ops:
            result[op_type] = {**rec, "query_ok": True, "reason": "folded_no_layer"}
            print(f"  {op_type:<20} FOLDED（不进 blob）")
            continue
        xml, wbin = export_ir(g, weight_dtype="float32")
        ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.inputs)]
        outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.outputs)]
        names = comp.query_network(xml, wbin, ins, outs)
        ok = len(names) > 0
        result[op_type] = {**rec, "query_ok": ok, "layers": names}
        print(f"  {op_type:<20} {'SUPPORTED' if ok else 'NOT-SUPPORTED'} layers={len(names)}")
    except Exception as e:
        result[op_type] = {**rec, "query_ok": False, "reason": f"{type(e).__name__}: {e}"}
        print(f"  {op_type:<20} ERROR {type(e).__name__}: {e}")

qn_ok = sum(1 for v in result.values() if v.get("query_ok"))

# 与真编译结论对照
cap_path = os.path.join(ROOT, "bench", "s2_op_capability.json")
mismatch = []
if os.path.exists(cap_path):
    cap = json.load(open(cap_path, encoding="utf-8"))
    for k, v in result.items():
        c = cap.get(k, {}).get("ok")
        if c is not None and bool(c) != bool(v.get("query_ok")):
            mismatch.append({"op": k, "compile": c, "query": v.get("query_ok")})

out = {"total": len(all_ops), "query_supported": qn_ok,
       "mismatch_vs_compile": mismatch, "ops": result}
p = os.path.join(ROOT, "bench", "s2_query_network.json")
json.dump(out, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\nQueryNetwork 支持 {qn_ok}/{len(all_ops)}")
print(f"与真编译结论冲突: {len(mismatch)}  {mismatch[:5]}")
print("saved ->", p)
