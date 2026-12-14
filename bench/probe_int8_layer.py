"""单层 int8 权重探针：把 MatMul 权重做 per-channel 对称量化，插 DequantizeLinear，
量 NPU 编译后的内存增量与数值精度（对比 f16 原图）。
"""
import argparse
import os
import shutil

import numpy as np
import onnx
import openvino as ov
import psutil
from onnx import TensorProto, helper, numpy_helper

DEC = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"
NEG = -65504.0


def rss():
    return psutil.Process().memory_info().rss / 2 ** 30


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def quantize(src, dst):
    m = onnx.load(src)
    g = m.graph
    init = {t.name: t for t in g.initializer}
    new_init, drop, done, added = [], set(), {}, 0
    new_nodes = []
    for node in g.node:
        nm = node.input[1] if node.op_type == "MatMul" and len(node.input) > 1 else None
        if nm is None or nm not in init or nm in drop or nm in done:
            if nm is not None and nm in done:
                node.input[1] = done[nm]
            new_nodes.append(node)
            continue
        w = numpy_helper.to_array(init[nm]).astype(np.float32)
        if w.ndim != 2 or min(w.shape) < 256:
            new_nodes.append(node)
            continue  # 小常量（如 RoPE 置换矩阵）不量化
        amax = np.abs(w).max(axis=0)          # w 是 [in, out]，per-output-channel
        scale = np.maximum(amax / 127.0, 1e-8).astype(np.float16)
        q = np.clip(np.round(w / scale.astype(np.float32)[None, :]), -127, 127).astype(np.int8)

        base = nm + "_i8"
        new_init.append(numpy_helper.from_array(q, base))
        new_init.append(numpy_helper.from_array(scale, base + "_scale"))
        new_init.append(numpy_helper.from_array(np.zeros(q.shape[1], np.int8), base + "_zp"))
        dq = base + "_dq"
        new_nodes.append(helper.make_node(
            "DequantizeLinear", [base, base + "_scale", base + "_zp"], [dq], axis=1))
        node.input[1] = dq
        new_nodes.append(node)
        done[nm] = dq
        drop.add(nm)
        added += 1
    g.ClearField("node")
    g.node.extend(new_nodes)
    # 删除被替换的原始权重
    keep = [t for t in g.initializer if t.name not in drop]
    g.ClearField("initializer")
    g.initializer.extend(keep + new_init)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"quantized {added} MatMul, {os.path.getsize(src)/2**20:.0f}MB → {os.path.getsize(dst)/2**20:.0f}MB")
    return added


def measure(path, dev="NPU"):
    core = ov.Core()
    m = core.read_model(path)
    cm = core.compile_model(m, dev)
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--kv", type=int, default=32)
    a = ap.parse_args()

    src = os.path.join(DEC, f"dec_full_L{a.layer}_kv{a.kv}.onnx")
    dst = os.path.join(DEC, f"dec_full_L{a.layer}_kv{a.kv}_i8.onnx")
    if not os.path.exists(dst):
        quantize(src, dst)

    rng = np.random.default_rng(7)
    hidden = (rng.standard_normal((1, 1, 2560)) * 0.5).astype(np.float16)
    feed = {
        "hidden": hidden,
        "past_k": np.zeros((1, 16, a.kv, 256), np.float16),
        "past_v": np.zeros((1, 16, a.kv, 256), np.float16),
        "cos": np.ones((1, 1, 1, 64), np.float16),
        "sin": np.zeros((1, 1, 1, 64), np.float16),
        "mask": np.zeros((1, 1, 1, a.kv), np.float16),
        "pos_idx": np.zeros((16, 3), np.int64),
    }

    # 先跑 f16
    r0 = rss()
    cm16 = measure(src)
    r16 = rss() - r0
    out16 = np.asarray(cm16(feed)[cm16.outputs[0]]).astype(np.float32)
    del cm16

    r1 = rss()
    cm8 = measure(dst)
    r8 = rss() - r1
    out8 = np.asarray(cm8(feed)[cm8.outputs[0]]).astype(np.float32)

    print(f"RSS +{r16*1024:.0f}MB (f16)   +{r8*1024:.0f}MB (int8)")
    print("COS_OUT", f"{cos(out8, out16):.6f}")
    print("MAXDIFF", float(np.abs(out8 - out16).max()))


if __name__ == "__main__":
    main()