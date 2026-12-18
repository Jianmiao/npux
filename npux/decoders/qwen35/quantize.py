"""把 decode 图里的 MatMul 权重做 per-output-channel 量化（含 DequantizeLinear）。

- `quantize(src, dst, bits=8)`：int8，权重 [in,out]，per-output-channel。
- `bits=4`：同样的口径，但权重存成 ONNX INT4（每字节两个值、低位在前）。
  实测 blob 精确是 int8 的一半，延迟还低 30%（见 docs/p11_compatibility.md）。

小常量（RoPE 置换矩阵之类，2 维且有一轴 <256）一律不量化。
"""
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _pack_int4(vals):
    """int4 打包：每字节两个值，低位在前；按行主序两两成对。"""
    flat = np.asarray(vals, np.int8).reshape(-1)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, np.int8)])
    lo = (flat[0::2] & 0xF).astype(np.uint8)
    hi = (flat[1::2] & 0xF).astype(np.uint8)
    return (lo | (hi << 4)).tobytes()


def _int4_tensor(name, q):
    tp = TensorProto()
    tp.name = name
    tp.data_type = TensorProto.INT4
    tp.dims.extend(list(q.shape))
    tp.raw_data = _pack_int4(q)
    return tp


def quantize(src, dst, verbose=True, bits=8, check=True, group=0):
    m = onnx.load(src)
    g = m.graph
    # 不整体升 opset：图里还有 ReduceMean(axes 属性) 这类老写法，升到 21 会被 checker 判非法。
    # INT4 张量在 OV 的 reader 里与 opset 无关（实测能读能编），所以只跳过 checker。
    init = {t.name: t for t in g.initializer}
    new_init, drop, done, added = [], set(), {}, 0
    new_nodes = []
    qmax = 127.0 if bits == 8 else 7.0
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
            continue
        amax = np.abs(w).max(axis=0)          # w 是 [in, out]，per-output-channel
        scale = np.maximum(amax / qmax, 1e-8).astype(np.float16)
        q = np.clip(np.round(w / scale.astype(np.float32)[None, :]), -qmax, qmax).astype(np.int8)

        base = nm + f"_i{bits}"
        if bits == 4 and group > 1 and w.shape[0] % group == 0:
            # 分组：把 [K,N] 看成 [K/group, group*N]，沿轴 0 每 group 个元素一个标量 scale
            # （Q4_0 粒度）。OV 不支持 opset21 的 block_size，所以用 reshape + 轴 0 反量化。
            kk, nn = w.shape
            gg = kk // group
            wg = w.reshape(gg, group * nn)
            amax = np.abs(wg).max(axis=1)
            scale = np.maximum(amax / qmax, 1e-8).astype(np.float16)
            q = np.clip(np.round(wg / scale.astype(np.float32)[:, None]), -qmax, qmax).astype(np.int8)
            new_init.append(_int4_tensor(base, q))
            new_init.append(numpy_helper.from_array(scale, base + "_scale"))
            new_init.append(numpy_helper.from_array(np.zeros((gg,), np.int8), base + "_zp"))
            new_init.append(numpy_helper.from_array(np.array([kk, nn], np.int64), base + "_shape"))
            dq = base + "_dq"
            new_nodes.append(helper.make_node(
                "DequantizeLinear", [base, base + "_scale", base + "_zp"], [base + "_g"], axis=0))
            new_nodes.append(helper.make_node("Reshape", [base + "_g", base + "_shape"], [dq]))
            node.input[1] = dq
            new_nodes.append(node)
            done[nm] = dq
            drop.add(nm)
            added += 1
            continue
        if bits == 8:
            new_init.append(numpy_helper.from_array(q, base))
            zp = np.zeros(q.shape[1], np.int8)
        else:
            new_init.append(_int4_tensor(base, q))
            zp = np.zeros(q.shape[1], np.int8)
        new_init.append(numpy_helper.from_array(scale, base + "_scale"))
        new_init.append(numpy_helper.from_array(zp, base + "_zp"))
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
    keep = [t for t in g.initializer if t.name not in drop]
    g.ClearField("initializer")
    g.initializer.extend(keep + new_init)
    if check and bits == 8:
        onnx.checker.check_model(m)
    onnx.save(m, dst)
    if verbose:
        print(f"quantized {added} MatMul (int{bits}), {os.path.getsize(src)/2**20:.0f}MB → "
              f"{os.path.getsize(dst)/2**20:.0f}MB")
    return added