"""NPUX 自研 IR 图的 JSON 序列化（不依赖 ONNX）。

WeightPack 用这套格式保存每个 segment 的图结构：
  * ``graph.json`` 只存输入/输出/算子/shape/dtype 和**未抽取的常量权重**；
  * 抽取进权重池的大权重由 executor 从 ``weights.bin`` + manifest 的
    offset/nbytes/shape/dtype 还原，避免重复存一份权重。

支持 JSON 原生 attrs 及 numpy 数组（base64 保存）。
"""

from __future__ import annotations

import base64
import json
import os

import numpy as np

from . import DTYPES, Graph, Op, Tensor

GRAPH_FORMAT_VERSION = 1


def _encode_value(v):
    if isinstance(v, np.ndarray):
        a = np.ascontiguousarray(v)
        return {
            "__ndarray__": True,
            "dtype": str(a.dtype),
            "shape": list(a.shape),
            "data": base64.b64encode(a.tobytes()).decode("ascii"),
        }
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [_encode_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _encode_value(x) for k, x in v.items()}
    if isinstance(v, bytes):
        return {"__bytes__": base64.b64encode(v).decode("ascii")}
    return v


def _decode_value(v):
    if isinstance(v, dict):
        if v.get("__ndarray__"):
            raw = base64.b64decode(v["data"])
            return np.frombuffer(raw, dtype=np.dtype(v["dtype"])).reshape(tuple(v["shape"])).copy()
        if "__bytes__" in v:
            return base64.b64decode(v["__bytes__"])
        return {k: _decode_value(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_decode_value(x) for x in v]
    return v


def graph_to_dict(graph: Graph, *, include_weights: bool = False,
                  weight_filter=None) -> dict:
    """Graph → JSON 可序列化 dict。

    ``include_weights=False`` 不写权重；``weight_filter(name)`` 可只保留指定常量。
    """
    weights = {}
    for name, arr in graph.weights.items():
        if not include_weights and weight_filter is None:
            continue
        if weight_filter is not None and not weight_filter(name):
            continue
        weights[name] = _encode_value(np.asarray(arr))
    return {
        "graph_version": GRAPH_FORMAT_VERSION,
        "name": graph.name,
        "inputs": [{"name": t.name, "shape": list(t.shape), "dtype": t.dtype}
                   for t in graph.inputs],
        "outputs": [{"name": t.name, "shape": list(t.shape), "dtype": t.dtype}
                    for t in graph.outputs],
        "ops": [
            {
                "type": op.type,
                "name": op.name,
                "inputs": list(op.inputs),
                "outputs": list(op.outputs),
                "attrs": _encode_value(dict(op.attrs)),
            }
            for op in graph.ops
        ],
        "weights": weights,
        "shapes": {str(k): list(v) for k, v in graph.shapes.items()},
        "dtypes": {str(k): str(v) for k, v in graph.dtypes.items()},
    }


def graph_from_dict(data: dict) -> Graph:
    """JSON dict → Graph（包含其中内嵌的常量权重）。"""
    if int(data.get("graph_version", 0)) != GRAPH_FORMAT_VERSION:
        raise ValueError(f"不支持的图格式版本：{data.get('graph_version')!r}")
    tensors = lambda items: [
        Tensor(str(t["name"]), tuple(int(x) for x in t["shape"]), str(t.get("dtype", "float32")))
        for t in items
    ]
    ops = [
        Op(
            str(o["type"]), str(o["name"]), list(o.get("inputs") or []),
            list(o.get("outputs") or []), _decode_value(dict(o.get("attrs") or {})),
        )
        for o in data.get("ops") or []
    ]
    weights = {}
    for name, raw in (data.get("weights") or {}).items():
        arr = _decode_value(raw)
        weights[str(name)] = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
    shapes = {str(k): tuple(int(x) for x in v) for k, v in (data.get("shapes") or {}).items()}
    dtypes = {str(k): str(v) for k, v in (data.get("dtypes") or {}).items()}
    return Graph(
        str(data.get("name") or "graph"),
        tensors(data.get("inputs") or []),
        tensors(data.get("outputs") or []),
        ops, weights, shapes, dtypes,
    )


def save_graph(graph: Graph, path: str, *, include_weights: bool = True, **kwargs) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(graph_to_dict(graph, include_weights=include_weights, **kwargs),
                  f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def load_graph(path: str) -> Graph:
    with open(path, "r", encoding="utf-8") as f:
        return graph_from_dict(json.load(f))


def dtype_of_name(name: str):
    """语义 dtype 名 → numpy dtype（未知返回 None）。"""
    np_dt = DTYPES.get(str(name).replace("torch.", ""))
    return np.dtype(np_dt) if np_dt is not None else None