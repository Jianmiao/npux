"""给 ONNX 图里的 l2norm 块插入按 head 的功率缩放，压住 f16 平方下溢。"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def const_value(m, name):
    for init in m.graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    return None


def patch(src, dst, target=32.0):
    m = onnx.load(src)
    prod = {}
    cons = {}
    for n in m.graph.node:
        for o in n.output:
            prod[o] = n
        for i in n.input:
            cons.setdefault(i, []).append(n)
    patched = set()
    added = 0
    for div in list(m.graph.node):
        if div.op_type != "Div":
            continue
        c0 = const_value(m, div.input[0])
        if c0 is None or np.asarray(c0).size != 1 or abs(float(c0) - 1.0) > 1e-6:
            continue
        sqrt = prod.get(div.input[1])
        if sqrt is None or sqrt.op_type != "Sqrt":
            continue
        add = prod.get(sqrt.input[0])
        if add is None or add.op_type != "Add":
            continue
        rs = prod.get(add.input[0])
        if rs is None or rs.op_type != "ReduceSum":
            continue
        sq = prod.get(rs.input[0])
        if sq is None or sq.op_type != "Mul" or sq.input[0] != sq.input[1]:
            continue
        x = sq.input[0]
        if x in patched:
            continue
        finals = [c for c in cons.get(div.output[0], []) if x in c.input]
        if not finals:
            continue
        final = finals[0]
        idx = list(m.graph.node).index(sq)
        tag = f"l2s{added}"
        rm = helper.make_node("ReduceMax", [x], [f"{tag}_max"], axes=[3], keepdims=1)
        sc = helper.make_node("Div", [f"{tag}_target", f"{tag}_max"], [f"{tag}_scale"])
        mu = helper.make_node("Mul", [x, f"{tag}_scale"], [f"{tag}_xs"])
        m.graph.initializer.append(helper.make_tensor(f"{tag}_target", TensorProto.FLOAT16, [], [target]))
        for j, n in enumerate([rm, sc, mu]):
            m.graph.node.insert(idx + j, n)
        for node in (sq, final):
            for i, inp in enumerate(node.input):
                if inp == x:
                    node.input[i] = f"{tag}_xs"
        patched.add(x)
        added += 1
        print("patch", tag, "x", x, "sq", sq.name, "final", final.name,
              "inputs", list(final.input))
    onnx.save(m, dst)
    print("patched blocks", added, "->", dst)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else r"bench\artifacts\qwen35_4b\chain_L0_seq8_sim.onnx"
    dst = sys.argv[2] if len(sys.argv) > 2 else r"bench\artifacts\qwen35_4b\chain_L0_seq8_scaled.onnx"
    patch(src, dst)
