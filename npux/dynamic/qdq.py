"""QDQ 权重图：把 MatMul/Gemm/Conv 的浮点权重换成 int8 + DequantizeLinear。

用于验证 NPU 端 int8 权重（动态 int8 池输入 + Convert/Subtract/Multiply 反量化）
路径：``build_dynamic_graph(..., extract_int8=True)`` 会把 int8 权重抽进 WeightPack
的 weights.bin（条目 dtype="int8"、无 scale_offset），blob 里保留 DequantizeLinear
节点；CPU/GPU 自研 IR 回退直接执行图中的 DequantizeLinear。
"""

from __future__ import annotations

import os

import numpy as np

from ..ir import Graph, Op

_QDQ_WEIGHT_OPS = {
    "MatMul": 1,
    "Gemm": 1,
    "Conv": 1,
}


def _channel_axis(op: Op, arr: np.ndarray) -> int:
    """权重按输出通道量化的轴：MatMul 取最后一维，Gemm 看 transB，Conv 取第 0 维。"""
    if op.type == "Conv":
        return 0
    if op.type == "Gemm":
        trans_b = int(op.attrs.get("transB", 0)) if op.attrs else 0
        return 0 if trans_b else arr.ndim - 1
    return arr.ndim - 1


def quantize_graph_qdq(graph: Graph, *, min_numel: int = 256,
                       ops=("MatMul", "Gemm", "Conv"),
                       per_channel: bool = True) -> tuple[Graph, dict]:
    """对称量化把目标算子的权重替换为 int8 + DequantizeLinear。

    per_channel=True（默认）按输出通道分别给 scale（MatMul 沿输出维、Conv 沿 O 维），
    否则退化为旧的 per-tensor 标量 scale。返回新的 Graph（原图不变）与统计 dict。
    缩放为零的权重跳过（不量化）。
    """
    target_ops = set(ops)
    weights = dict(graph.weights)
    shapes = dict(graph.shapes)
    dtypes = dict(graph.dtypes)
    new_ops: list[Op] = []
    inserted: dict[str, str] = {}
    stats = {
        "quantized": 0, "skipped": 0, "worst_rel": 0.0,
        "float_bytes": 0, "int8_bytes": 0, "names": [],
        "granularity": "per_channel" if per_channel else "per_tensor",
    }
    taken = set(graph.weights) | {t.name for t in graph.inputs} | {t.name for t in graph.outputs}
    for op in graph.ops:
        for t in op.outputs:
            taken.add(t)
    for op in graph.ops:
        if op.type not in target_ops or len(op.inputs) <= 1:
            new_ops.append(op)
            continue
        wname = op.inputs[1]
        arr = weights.get(wname)
        if arr is None or not isinstance(arr, np.ndarray):
            new_ops.append(op)
            continue
        if not np.issubdtype(arr.dtype, np.floating) or arr.size < int(min_numel):
            new_ops.append(op)
            continue
        w = np.asarray(arr, np.float32)
        amax = float(np.abs(w).max())
        if amax <= 0.0:
            stats["skipped"] += 1
            new_ops.append(op)
            continue
        axis = _channel_axis(op, w)
        if per_channel and w.ndim >= 2:
            red = tuple(i for i in range(w.ndim) if i != axis)
            amax_ch = np.max(np.abs(w), axis=red, keepdims=True).astype(np.float32)
            scale_arr = np.where(amax_ch > 0, amax_ch / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.round(w / scale_arr), -127, 127).astype(np.int8)
            deq = q.astype(np.float32) * scale_arr
            scale_const = scale_arr.reshape(-1).astype(np.float32)
            rel = float(np.abs(deq - w).max() / amax)
            attrs_dq = {"axis": int(axis)}
        else:
            scale = float(amax / 127.0)
            q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
            deq = q.astype(np.float32) * scale
            scale_const = np.asarray(scale, dtype=np.float32)
            rel = float(np.abs(deq - w).max() / amax)
            attrs_dq = {}
        stats["worst_rel"] = max(stats["worst_rel"], rel)

        if wname not in inserted:
            dq_name = f"{wname}__dq"
            k = 1
            while dq_name in taken:
                dq_name = f"{wname}__dq{k}"
                k += 1
            taken.add(dq_name)
            scale_name = f"{wname}__scale"
            zp_name = f"{wname}__zp"
            while scale_name in taken:
                scale_name += "_"
            taken.add(scale_name)
            while zp_name in taken:
                zp_name += "_"
            taken.add(zp_name)
            weights[wname] = q
            weights[scale_name] = scale_const
            weights[zp_name] = np.asarray(0, dtype=np.int8)
            shapes[dq_name] = tuple(arr.shape)
            dtypes[dq_name] = "float32"
            new_ops.append(Op(
                "DequantizeLinear", f"{op.name}/dq", [wname, scale_name, zp_name],
                [dq_name], attrs_dq,
            ))
            inserted[wname] = dq_name
            stats["quantized"] += 1
            stats["float_bytes"] += int(arr.nbytes)
            stats["int8_bytes"] += int(q.nbytes) + int(scale_const.nbytes) + 1
            stats["names"].append(wname)

        dq_name = inserted[wname]
        inputs = list(op.inputs)
        inputs[1] = dq_name
        new_ops.append(Op(op.type, op.name, inputs, list(op.outputs), dict(op.attrs)))

    g2 = Graph(
        f"{graph.name}_qdq", list(graph.inputs), list(graph.outputs), new_ops,
        weights, shapes, dtypes,
    )
    stats["worst_rel"] = round(float(stats["worst_rel"]), 8)
    stats["ratio"] = round(stats["int8_bytes"] / stats["float_bytes"], 4) if stats["float_bytes"] else 1.0
    return g2, stats


def export_qdq_pack(
    graph: Graph,
    out_dir: str,
    *,
    name: str | None = None,
    weight_dtype: str = "float16",
    min_numel: int = 256,
    min_weight_elems: int = 1,
    ops=("MatMul", "Gemm", "Conv"),
    per_channel: bool = True,
    log=print,
):
    """量化图里的 MatMul/Gemm/Conv 权重并导出成 WeightPack（int8 权重进动态池）。"""
    from .exporter import build_dynamic_graph
    from .weightpack import build_weightpack

    out_abs = os.path.abspath(out_dir)
    os.makedirs(out_abs, exist_ok=True)
    qg, stats = quantize_graph_qdq(graph, min_numel=min_numel, ops=ops, per_channel=per_channel)
    if stats["quantized"] == 0:
        raise ValueError("export_qdq_pack: 图中没有可量化的 MatMul/Gemm/Conv 浮点权重")
    manifest = build_dynamic_graph(
        qg, out_abs, name=name, weight_dtype=weight_dtype,
        min_weight_elems=min_weight_elems,
        extract_int8=True, kind="npux-qdq",
        extra_metadata={"qdq": stats}, log=log,
    )
    pack = build_weightpack(
        os.path.join(out_abs, "manifest.json"), out_abs, name=name,
        architecture="qdq", weight_dtype=weight_dtype,
        metadata={"qdq": stats}, log=None,
    )
    pack.validate()
    return pack