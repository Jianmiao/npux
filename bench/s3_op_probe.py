"""S3-2 压实：构造器用到的算子（Neg/ReduceMean/Sigmoid）NPU 到底支不支持。

S2 的 26 算子表来自 5 个 ONNX 的并集，不是 NPU 的能力全集。
llama/qwen2 构造器为了语义正确引入了 Neg（RoPE）、ReduceMean（RMSNorm）、Sigmoid（SiLU），
这三个没在表里 —— 于是直接判定「llama 全图跑不了 NPU」是不成立的，得实测。

手写最小 ONNX 图 → 自研 IR → vclQueryNetwork。同时对支持项做一次真编译确认。
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge import vcl
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

TMP = os.path.join(ROOT, "bench", "ir", "probe3")
os.makedirs(TMP, exist_ok=True)


def mk(op, path, in_shape, out_shape, consts=(), attrs=None):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, in_shape)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)
    ins = ["x"] + [c[0] for c in consts]
    node = helper.make_node(op, ins, ["y"], **(attrs or {}))
    ts = [helper.make_tensor(c[0], c[1], c[2], np.array(c[3], np.int64)) for c in consts]
    g = helper.make_graph([node], op, [x], [y], ts)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 9
    onnx.save(m, path)


def mk_pow(op, path, in_shape, out_shape, exp_val=2.0):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, in_shape)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)
    t = helper.make_tensor("e", TensorProto.FLOAT, [1], np.array([exp_val], np.float32))
    node = helper.make_node(op, ["x", "e"], ["y"])
    g = helper.make_graph([node], op, [x], [y], [t])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 9
    onnx.save(m, path)


# 待测：llama/qwen2 构造器实际用到但不在 26 表里的 3 个 + 2 个候选替代 + 2 个已知支持做对照
CASES = {}
for op in ("Neg", "Sigmoid", "Tanh", "Exp"):
    CASES[op] = (lambda p, o=op: mk(o, p, [2, 4], [2, 4]))
CASES["ReduceMean"] = lambda p: mk("ReduceMean", p, [2, 4, 8], [2, 4, 1],
                                  consts=[("axes", TensorProto.INT64, [1], [-1])],
                                  attrs={"keepdims": 1})
CASES["Pow"] = lambda p: mk_pow("Pow", p, [2, 4], [2, 4])
CASES["Erf"] = lambda p: mk("Erf", p, [2, 4], [2, 4])
CASES["LayerNormalization"] = lambda p: mk("LayerNormalization", p, [2, 8], [2, 8],
                                           attrs={"axis": -1, "epsilon": 1e-5})

comp = vcl.Compiler()
result = {}
for op, make in CASES.items():
    path = os.path.join(TMP, f"{op}.onnx")
    make(path)
    rec = {}
    try:
        g = OnnxFrontend().load(path)
        if not g.ops:
            rec = {"query_ok": True, "reason": "folded_no_layer"}
        else:
            xml, wbin = export_ir(g, weight_dtype="float32")
            ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.inputs)]
            outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.outputs)]
            names = comp.query_network(xml, wbin, ins, outs)
            rec = {"query_ok": len(names) > 0, "layers": names[:4], "n_layers": len(names),
                   "ir_ops": sorted({n.type for n in g.topo()})}
    except Exception as e:
        rec = {"query_ok": False, "error": f"{type(e).__name__}: {e}"}
    result[op] = rec
    print(f"  {op:<20} {'SUPPORTED' if rec.get('query_ok') else 'NOT-SUPPORTED'} "
          f"{rec.get('layers', rec.get('error', ''))}")

p = os.path.join(ROOT, "bench", "s3_op_probe.json")
json.dump(result, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nsaved ->", p)
