"""把最终 logits 投影（tied embedding，248320×2560）做成一张 f16 MatMul 图，跑到 GPU/NPU 上。

CPU numpy 每次要扫 2.54GB f32 权重，实测 1.1 s/token，是当前生成的最大瓶颈。
"""
import argparse
import os
import time

import numpy as np
import onnx
import openvino as ov
from onnx import TensorProto, helper, numpy_helper

import bf16_embed
from build_decode_graphs import DEC

N, H = 248320, 2560
PATH = os.path.join(DEC, "logits_proj_f16.onnx")


def build(chunk=8192):
    W = np.empty((H, N), np.float16)
    src = bf16_embed.embed_memmap()
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        W[:, s:e] = bf16_embed.bf16_to_f32(np.asarray(src[s:e])).astype(np.float16).T
    node = helper.make_node("MatMul", ["h", "w"], ["logits"])
    graph = helper.make_graph(
        [node], "logits_proj",
        [helper.make_tensor_value_info("h", TensorProto.FLOAT16, [1, H])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT16, [1, N])],
        initializer=[numpy_helper.from_array(W, "w")],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, PATH)
    print("saved", PATH, f"{os.path.getsize(PATH)/2**30:.2f} GB")


def bench(dev, reps=10):
    core = ov.Core()
    t0 = time.time()
    cm = core.compile_model(core.read_model(PATH), dev)
    print(f"compile {dev} {time.time()-t0:.1f}s")
    h = (np.random.default_rng(0).standard_normal((1, H)) * 0.1).astype(np.float16)
    r = cm([h])[cm.outputs[0]]
    print("out", np.asarray(r).shape)
    for _ in range(2):
        cm([h])
    t0 = time.perf_counter()
    for _ in range(reps):
        cm([h])
    dt = (time.perf_counter() - t0) / reps
    print(f"{dev} matmul {dt*1000:.1f} ms/infer")
    return dt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=int, default=0)
    ap.add_argument("--dev", default="GPU")
    a = ap.parse_args()
    if a.build or not os.path.exists(PATH):
        build()
    bench(a.dev)