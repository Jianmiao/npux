"""l2norm 子图逐节点对比。"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen35_4b_probe import OUT
from npu_blob_cache import BlobCache
import openvino as ov

x = np.load(os.path.join(OUT, "l2_in.npy"))


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


nodes = [
    helper.make_node("Mul", ["x", "x"], ["sq"]),
    helper.make_node("ReduceSum", ["sq", "axes"], ["sum"], keepdims=1),
    helper.make_node("Add", ["sum", "eps"], ["sum2"]),
    helper.make_node("Sqrt", ["sum2"], ["den"]),
    helper.make_node("Div", ["one", "den"], ["y"]),
]
inits = [
    helper.make_tensor("axes", TensorProto.INT64, [1], [3]),
    helper.make_tensor("eps", TensorProto.FLOAT16, [], [1e-6]),
    helper.make_tensor("one", TensorProto.FLOAT16, [], [1.0]),
]
outs = [helper.make_tensor_value_info(n, TensorProto.FLOAT16, None) for n in ["sq", "sum", "sum2", "den", "y"]]
graph = helper.make_graph(nodes, "l2", [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 8, 32, 128])], outs, inits)
m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
m.ir_version = 9
p = os.path.join(OUT, "l2_stages.onnx")
onnx.save(m, p)

cache = BlobCache(os.path.join(OUT, "blobs_l2"))
net, hit = cache.load(p, "l2_stages")
yn = net.run({"x": x.astype(np.float16)})
net.close()
core = ov.Core()
cm = core.compile_model(core.read_model(p), "CPU")
res = cm({"x": x.astype(np.float16)})
print("names", list(yn.keys()), [o.get_any_name() for o in cm.outputs])
for i, name in enumerate(["sq", "sum", "sum2", "den", "y"]):
    a = np.asarray(list(yn.values())[i])
    b = np.asarray(res[cm.outputs[i]])
    print(name, "cos", cos(a, b), "norm", np.linalg.norm(a.astype(np.float64)),
          np.linalg.norm(b.astype(np.float64)), "min", float(np.min(a)), float(np.min(b)),
          "max", float(np.max(a)), float(np.max(b)))
    if name in ("sum2", "den"):
        flat_a = a.reshape(-1); flat_b = b.reshape(-1)
        idx = np.argsort(flat_a)[:5]
        print("  smallest npu", flat_a[idx], "ov", flat_b[idx])
