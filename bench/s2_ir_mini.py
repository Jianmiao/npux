"""用最小图逐算子定位 IR 导出格式问题。"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import openvino as ov

from npuforge.frontend.ir_export import export_ir
from npuforge.ir import GraphBuilder

OUT = os.path.join(ROOT, "bench", "ir")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1)


def try_read(tag, g):
    xml, wbin = export_ir(g)
    xp = os.path.join(OUT, f"mini_{tag}.xml")
    open(xp, "wb").write(xml)
    open(os.path.join(OUT, f"mini_{tag}.bin"), "wb").write(wbin)
    try:
        m = ov.Core().read_model(xp)
        print(f"  {tag:12s} OK   ops={len(g.ops)} out={[o.shape for o in m.outputs]}")
        return m
    except Exception as e:
        msg = str(e).replace("\n", " ")[:200]
        print(f"  {tag:12s} FAIL {msg}")
        return None


def mlp():
    b = GraphBuilder("mlp")
    b.add_input("x", (1, 64, 512), "float32")
    b.add_weight("W", (rng.standard_normal((512, 512)) * 0.05).astype(np.float32))
    b.add_op("MatMul", ["x", "W"], ["mm"], name="MatMul_0")
    b.set_shape("mm", (1, 64, 512))
    b.add_op("Relu", ["mm"], ["y"], name="Relu_0")
    b.set_shape("y", (1, 64, 512))
    b.add_output("y", (1, 64, 512), "float32")
    return b.build()


def conv():
    b = GraphBuilder("conv")
    b.add_input("x", (1, 3, 32, 32), "float32")
    b.add_weight("Wc", (rng.standard_normal((8, 3, 3, 3)) * 0.1).astype(np.float32))
    b.add_weight("Bc", np.zeros(8, np.float32))
    b.add_op("Conv", ["x", "Wc", "Bc"], ["c"], name="Conv_0",
             strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1], group=1)
    b.set_shape("c", (1, 8, 32, 32))
    b.add_op("Relu", ["c"], ["r"], name="Relu_0")
    b.set_shape("r", (1, 8, 32, 32))
    b.add_op("MaxPool", ["r"], ["p"], name="MaxPool_0",
             kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0])
    b.set_shape("p", (1, 8, 16, 16))
    b.add_op("GlobalAveragePool", ["p"], ["gap"], name="GAP_0")
    b.set_shape("gap", (1, 8, 1, 1))
    b.add_op("Flatten", ["gap"], ["f"], name="Flatten_0")
    b.set_shape("f", (1, 8))
    b.add_weight("Wf", (rng.standard_normal((8, 4)) * 0.1).astype(np.float32))
    b.add_weight("Bf", np.zeros(4, np.float32))
    b.add_op("Gemm", ["f", "Wf", "Bf"], ["y"], name="Gemm_0",
             alpha=1.0, beta=1.0, transA=0, transB=1)
    b.set_shape("y", (1, 4))
    b.add_output("y", (1, 4), "float32")
    return b.build()


def addres():
    b = GraphBuilder("addres")
    b.add_input("x", (1, 8, 8, 8), "float32")
    b.add_weight("W1", (rng.standard_normal((8, 8, 3, 3)) * 0.1).astype(np.float32))
    b.add_op("Conv", ["x", "W1"], ["c1"], name="Conv_0",
             strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1], group=1)
    b.set_shape("c1", (1, 8, 8, 8))
    b.add_op("Add", ["c1", "x"], ["a"], name="Add_0")
    b.set_shape("a", (1, 8, 8, 8))
    b.add_op("Relu", ["a"], ["y"], name="Relu_0")
    b.set_shape("y", (1, 8, 8, 8))
    b.add_output("y", (1, 8, 8, 8), "float32")
    return b.build()


def conv_bias():
    b = GraphBuilder("convb")
    b.add_input("x", (1, 3, 32, 32), "float32")
    b.add_weight("Wc", (rng.standard_normal((8, 3, 3, 3)) * 0.1).astype(np.float32))
    b.add_weight("Bc", np.zeros(8, np.float32))
    b.add_op("Conv", ["x", "Wc", "Bc"], ["c"], name="Conv_0",
             strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1], group=1)
    b.set_shape("c", (1, 8, 32, 32))
    b.add_op("Relu", ["c"], ["y"], name="Relu_0")
    b.set_shape("y", (1, 8, 32, 32))
    b.add_output("y", (1, 8, 32, 32), "float32")
    return b.build()


def maxpool():
    b = GraphBuilder("mp")
    b.add_input("x", (1, 8, 32, 32), "float32")
    b.add_op("MaxPool", ["x"], ["y"], name="MaxPool_0",
             kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0])
    b.set_shape("y", (1, 8, 16, 16))
    b.add_output("y", (1, 8, 16, 16), "float32")
    return b.build()


def gap():
    b = GraphBuilder("gap")
    b.add_input("x", (1, 8, 16, 16), "float32")
    b.add_op("GlobalAveragePool", ["x"], ["y"], name="GAP_0")
    b.set_shape("y", (1, 8, 1, 1))
    b.add_output("y", (1, 8, 1, 1), "float32")
    return b.build()


def flatten():
    b = GraphBuilder("fl")
    b.add_input("x", (1, 8, 1, 1), "float32")
    b.add_op("Flatten", ["x"], ["y"], name="Flatten_0")
    b.set_shape("y", (1, 8))
    b.add_output("y", (1, 8), "float32")
    return b.build()


def gemm():
    b = GraphBuilder("gm")
    b.add_input("x", (1, 8), "float32")
    b.add_weight("Wf", (rng.standard_normal((4, 8)) * 0.1).astype(np.float32))
    b.add_weight("Bf", np.zeros(4, np.float32))
    b.add_op("Gemm", ["x", "Wf", "Bf"], ["y"], name="Gemm_0",
             alpha=1.0, beta=1.0, transA=0, transB=1)
    b.set_shape("y", (1, 4))
    b.add_output("y", (1, 4), "float32")
    return b.build()


def depthwise():
    b = GraphBuilder("dw")
    b.add_input("x", (1, 32, 16, 16), "float32")
    b.add_weight("W", (rng.standard_normal((32, 1, 3, 3)) * 0.1).astype(np.float32))
    b.add_op("Conv", ["x", "W"], ["c"], name="Conv_dw",
             strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1], group=32)
    b.set_shape("c", (1, 32, 16, 16))
    b.add_output("c", (1, 32, 16, 16), "float32")
    return b.build()


print("[mini IR 读通性检查]")
try_read("depthwise", depthwise())
try_read("mlp", mlp())
try_read("conv_bias", conv_bias())
try_read("maxpool", maxpool())
try_read("gap", gap())
try_read("flatten", flatten())
try_read("gemm", gemm())
try_read("add_residual", addres())
