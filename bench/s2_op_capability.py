"""逐算子能力标定：把每种算子截成最小子图，用 VCL 真编译一次，编译通过才算支持。

比 QueryNetwork 的 "may support" 更强——它回答的是 "does support"。
结果落 bench/s2_op_capability.json，供切分器与 NpuBackend.supports() 使用。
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
TMP = os.path.join(ROOT, "bench", "ir", "cap")
os.makedirs(TMP, exist_ok=True)

inventory = json.load(open(os.path.join(ROOT, "bench", "s2_op_inventory.json"), encoding="utf-8"))
all_ops = set(inventory["union"].keys())
print("待标定算子:", len(all_ops), sorted(all_ops))

# 建立 算子 -> (模型, 节点序号) 的首个可用样本
samples = {}
for fname in MODELS:
    m = onnx.load(os.path.join(ROOT, "models", fname))
    for i, n in enumerate(m.graph.node):
        if n.op_type in all_ops and n.op_type not in samples:
            samples[n.op_type] = (fname, i)

comp = vcl.Compiler()


def build_minimal(op_type, path):
    """extract_model 对某些算子的 shape 推导会失败，手工构最小图补上。"""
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


result = {}
for op_type in sorted(all_ops):
    if op_type not in samples:
        result[op_type] = {"ok": False, "reason": "no_sample"}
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
            result[op_type] = {**rec, "ok": False, "reason": "extract_fail"}
            print(f"  {op_type:<20} EXTRACT FAIL")
            continue
    try:
        g = OnnxFrontend().load(sub)
        xml, wbin = export_ir(g, weight_dtype="float32")
        if not g.ops:
            result[op_type] = {**rec, "ok": True, "reason": "folded_no_layer"}
            print(f"  {op_type:<20} FOLDED（不进 blob）")
            continue
        ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.inputs)]
        outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.outputs)]
        blob = comp.compile(xml, wbin, ins, outs)
        result[op_type] = {**rec, "ok": True, "blob_bytes": len(blob),
                           "layers": len(g.ops)}
        print(f"  {op_type:<20} OK   layers={len(g.ops)} blob={len(blob)}B")
    except Exception as e:
        msg = str(e).replace("\n", " ")[:180]
        result[op_type] = {**rec, "ok": False, "reason": f"{type(e).__name__}: {msg}"}
        print(f"  {op_type:<20} FAIL {msg[:100]}")

comp.close()
ok = [k for k, v in result.items() if v.get("ok")]
print(f"\n可编译 {len(ok)}/{len(result)}")
json.dump(result, open(os.path.join(ROOT, "bench", "s2_op_capability.json"), "w"),
          indent=2, ensure_ascii=False)
print("saved -> bench/s2_op_capability.json")
