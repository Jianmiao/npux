"""4bit 的两种缩放粒度对比（同一随机权重矩阵，vs f32 参考）：

1. per-column：每列一个 scale（axis=1），就是现在跑出 cos 0.906 的方案；
2. group（Q4_0 粒度）：把权重 reshape 成 [K/32, 32*N]，每 32 个元素一个标量 scale（axis=0），
   算完再 reshape 回 [K,N]。不需要 opset 21 的 block_size，OV 能过。

    python bench/probe_int4_block.py [--k 2560] [--n 4096] [--block 32]
"""
import argparse
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _pack(vals):
    flat = np.asarray(vals, np.int8).reshape(-1)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, np.int8)])
    return ((flat[0::2] & 0xF).astype(np.uint8) | ((flat[1::2] & 0xF).astype(np.uint8) << 4)).tobytes()


def _t4(name, q):
    tp = TensorProto()
    tp.name = name
    tp.data_type = TensorProto.INT4
    tp.dims.extend(list(q.shape))
    tp.raw_data = _pack(q)
    return tp


def build(k, n, block, scheme, w=None):
    if w is None:
        w = (np.random.default_rng(0).standard_normal((k, n)) * 0.02).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, k])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, n])

    if scheme == "percol":
        amax = np.abs(w).max(axis=0)
        scale = np.maximum(amax / 7.0, 1e-8).astype(np.float16)
        q = np.clip(np.round(w / scale.astype(np.float32)[None, :]), -7, 7).astype(np.int8)
        inits = [_t4("w_q", q), numpy_helper.from_array(scale, "w_s"),
                 numpy_helper.from_array(np.zeros((n,), np.int8), "w_z")]
        nodes = [helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_z"], ["w_dq"], axis=1),
                 helper.make_node("MatMul", ["x", "w_dq"], ["y"])]
    else:  # group
        g = k // block
        wg = w.reshape(g, block * n)
        amax = np.abs(wg).max(axis=1)
        scale = np.maximum(amax / 7.0, 1e-8).astype(np.float16)
        q = np.clip(np.round(wg / scale.astype(np.float32)[:, None]), -7, 7).astype(np.int8)
        inits = [_t4("w_q", q), numpy_helper.from_array(scale, "w_s"),
                 numpy_helper.from_array(np.zeros((g,), np.int8), "w_z"),
                 numpy_helper.from_array(np.array([k, n], np.int64), "shape")]
        nodes = [helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_z"], ["w_dq"], axis=0),
                 helper.make_node("Reshape", ["w_dq", "shape"], ["w_r"]),
                 helper.make_node("MatMul", ["x", "w_r"], ["y"])]
    m = helper.make_model(helper.make_graph(nodes, f"mm_{scheme}", [x], [y], inits),
                          opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    return m, w


def run(scheme, k, n, block, tag):
    import openvino as ov

    m, w = build(k, n, block, scheme)
    p = os.path.join(os.path.dirname(__file__), "artifacts", f"probe_{scheme}.onnx")
    onnx.save(m, p)
    core = ov.Core()
    try:
        cm = core.compile_model(core.read_model(p), "NPU")
    except Exception as e:
        print(f"{tag}: NPU 编译失败 {type(e).__name__} {str(e)[:200]}")
        return None
    x = np.random.default_rng(1).standard_normal((1, k)).astype(np.float16)
    out = np.asarray(cm({cm.inputs[0]: x})[cm.outputs[0]], np.float32).reshape(-1)
    ref = (x.astype(np.float32) @ w).reshape(-1)
    cos = float(out @ ref / (np.linalg.norm(out) * np.linalg.norm(ref)))
    print(f"{tag}: onnx {os.path.getsize(p)/2**20:.1f} MB  cos(vs f32)={cos:.6f}")
    return cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2560)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--block", type=int, default=32)
    a = ap.parse_args()
    run("percol", a.k, a.n, a.block, "per-column int4")
    run("group", a.k, a.n, a.block, f"group{a.block}   int4")


if __name__ == "__main__":
    main()