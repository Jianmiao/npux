"""把 ONNX 里的 MatMul 权重改成 int8 + DequantizeLinear（QDQ）。

权重按输出通道对称量化；scale 用 f16，保证 DequantizeLinear 输出与 MatMul
的 f16 输入同类型。图导出后不再做 onnxsim，避免把 QDQ 折叠回 f32。

用法：
  .venv\\Scripts\\python.exe bench\\p11_qdq.py in.onnx out.onnx
"""
import argparse
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def quant_per_col(w: np.ndarray, bits=8, scale_dtype=np.float16, percentile=100.0):
    """w: [in, out]；按输出列量化。返回 (int8 [in,out], scale [out])。

    percentile < 100 时按列取绝对值分位数做裁剪，抑制单列离群值把 scale 撑大；
    默认 100 仍走 max-abs，与旧行为一致。
    """
    w = np.asarray(w, np.float32)
    qmax = (1 << (bits - 1)) - 1
    abs_w = np.abs(w)
    if percentile < 100.0:
        amax = np.percentile(abs_w, percentile, axis=0)
    else:
        amax = abs_w.max(axis=0)
    scale = np.maximum(amax / qmax, 1e-12).astype(np.float32)
    q = np.clip(np.round(w / scale.reshape(1, -1)), -qmax - 1, qmax).astype(np.int8)
    return q, scale.astype(scale_dtype)


def quant_group(w: np.ndarray, group=32, bits=8, scale_dtype=np.float16):
    """w: [in, out]；按输入维 group 分组量化。返回 (int8, scale[in/g, out])。"""
    w = np.asarray(w, np.float32)
    qmax = (1 << (bits - 1)) - 1
    inp, out = w.shape
    g = int(group)
    if inp % g:
        raise ValueError(f"group {g} 不整除输入维 {inp}")
    wr = w.reshape(inp // g, g, out)
    amax = np.abs(wr).max(axis=1)
    scale = np.maximum(amax / qmax, 1e-12).astype(np.float32)
    q = np.clip(np.round(wr / scale[:, None, :]), -qmax - 1, qmax).astype(np.int8)
    return q.reshape(inp, out), scale.astype(scale_dtype)


def _to_f32_tensor(t):
    if t.data_type == TensorProto.FLOAT16:
        a = numpy_helper.to_array(t).astype(np.float32)
        return numpy_helper.from_array(a, t.name)
    return t



def quantize_onnx(src, dst, min_numel=256, percentile=100.0, group=1):
    m = onnx.load(src)
    io_f32 = any(vi.type.tensor_type.elem_type == TensorProto.FLOAT for vi in m.graph.input)
    scale_dtype = np.float32 if io_f32 else np.float16
    init = {i.name: i for i in m.graph.initializer}
    vals = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    new_inits, new_nodes = [], []
    replaced = {}
    total_f32 = total_i8 = 0

    for node in m.graph.node:
        if node.op_type == "MatMul":
            for idx, name in enumerate(node.input):
                if name not in vals:
                    continue
                w = vals[name]
                if w.ndim != 2 or w.size < min_numel or w.dtype not in (np.float16, np.float32):
                    continue
                if name in replaced:
                    node.input[idx] = replaced[name]
                    continue
                base = f"{name}_qdq"
                if group and group > 1:
                    q, scale = quant_group(w.astype(np.float32), group=group,
                                           scale_dtype=scale_dtype)
                    qi, si, di = base + "_q", base + "_s", base + "_d"
                    cast, resh, unsq, mul = (base + "_cast", base + "_resh",
                                             base + "_unsq", base + "_mul")
                    shape_g = base + "_shape_g"
                    shape_flat = base + "_shape_flat"
                    axes = base + "_axes"
                    inp, out = w.shape
                    new_inits.append(numpy_helper.from_array(q, qi))
                    new_inits.append(numpy_helper.from_array(scale, si))
                    new_inits.append(numpy_helper.from_array(
                        np.asarray([inp // group, group, out], np.int64), shape_g))
                    new_inits.append(numpy_helper.from_array(
                        np.asarray([inp, out], np.int64), shape_flat))
                    new_inits.append(numpy_helper.from_array(np.asarray([1], np.int64), axes))
                    new_nodes.append(helper.make_node(
                        "Cast", [qi], [cast], name=base + "_cast_n",
                        to=TensorProto.FLOAT16 if scale_dtype == np.float16 else TensorProto.FLOAT))
                    new_nodes.append(helper.make_node(
                        "Reshape", [cast, shape_g], [resh], name=base + "_resh_n"))
                    new_nodes.append(helper.make_node(
                        "Unsqueeze", [si, axes], [unsq], name=base + "_unsq_n"))
                    new_nodes.append(helper.make_node(
                        "Mul", [resh, unsq], [mul], name=base + "_mul_n"))
                    new_nodes.append(helper.make_node(
                        "Reshape", [mul, shape_flat], [di], name=base + "_flat_n"))
                    print(f"[qdq-g{group}] {name} {w.shape} -> int8 {w.nbytes/2**20:.1f}MB")
                else:
                    q, scale = quant_per_col(w.astype(np.float32), scale_dtype=scale_dtype,
                                             percentile=percentile)
                    qi, si, zi, di = base + "_q", base + "_s", base + "_z", base + "_d"
                    new_inits.append(numpy_helper.from_array(q, qi))
                    new_inits.append(numpy_helper.from_array(scale, si))
                    new_inits.append(numpy_helper.from_array(np.asarray(0, np.int8), zi))
                    new_nodes.append(helper.make_node(
                        "DequantizeLinear", [qi, si, zi], [di], name=base, axis=1))
                    print(f"[qdq] {name} {w.shape} {w.dtype}->int8 {w.nbytes/2**20:.1f}MB")
                replaced[name] = di
                node.input[idx] = di
                total_f32 += int(w.nbytes)
                total_i8 += int(q.nbytes + scale.nbytes)
        new_nodes.append(node)

    # 删掉已经被替换的旧 initializer；保留其他权重
    keep = [i for i in m.graph.initializer if i.name not in replaced]
    del m.graph.initializer[:]
    m.graph.initializer.extend(keep)
    m.graph.initializer.extend(new_inits)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)

    # 保留原图 f16 激活/常量；QDQ 的 DequantizeLinear 输出也按 f16 处理。
    # 按节点顺序插入了 DequantizeLinear，已是拓扑序；再做一次 shape 推导与校验。
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"[qdq] {src} -> {dst}; f16 {total_f32/2**20:.1f}MB -> int8+q {total_i8/2**20:.1f}MB; "
          f"nodes={len(m.graph.node)}")
    return {"f16_mb": round(total_f32 / 2**20, 1), "int8_mb": round(total_i8 / 2**20, 1),
            "replaced": len(replaced)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    quantize_onnx(args.src, args.dst)


if __name__ == "__main__":
    sys.exit(main())
