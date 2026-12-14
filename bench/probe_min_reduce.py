"""最小复现：f16 的 ReduceMean + Add 标量常量，看 VCL 到底卡在哪。

用真 ONNX 模型（内存里造，不落盘）走自研前端 → 自研 IR → VCL，避免大图干扰。
"""
import time

import numpy as np
import onnx
from onnx import TensorProto, helper

from npuforge import vcl
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend


def make_model(dtype=TensorProto.FLOAT):
    x = helper.make_tensor_value_info("x", dtype, [1, 1, 2560])
    y = helper.make_tensor_value_info("y", dtype, [1, 1, 1])
    eps = helper.make_tensor("eps", TensorProto.FLOAT, [], np.array([1e-6], np.float32))
    rm = helper.make_node("ReduceMean", ["x"], ["m"], axes=[2], keepdims=1)
    add = helper.make_node("Add", ["m", "eps"], ["y"])
    g = helper.make_graph([rm, add], "mini", [x], [y], [eps])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])


def main():
    for wdt, prec in (("float32", "f32"), ("float16", "f16")):
        m = make_model()
        gr = OnnxFrontend().load_proto(m, "mini")
        xml, wbin = export_ir(gr, weight_dtype=wdt)
        ins = [vcl.TensorSpec(0, prec, 3)]
        outs = [vcl.TensorSpec(0, prec, 3)]
        t0 = time.time()
        try:
            blob = vcl.Compiler().compile(xml, wbin, ins, outs)
            print(f"{wdt}: OK {len(blob) / 1024:.0f} KB，{time.time() - t0:.2f}s")
        except Exception as e:
            print(f"{wdt}: 失败 {str(e)[-260:]}")


if __name__ == "__main__":
    main()