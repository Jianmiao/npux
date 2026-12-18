"""NPUX IR 图 → 动态权重 segment 导出器。

把 ``npux.ir.Graph`` 里的大浮点权重抽成动态 graph input，编译无权重 blob，
并把权重按 256B 对齐写入 weights.bin 权重池；同时用自研 IR JSON
（``graph.json``）保存图结构供 CPU/GPU 回退直接执行，不依赖 ONNX。

``build_dynamic_onnx`` 仅作为可选的外部模型导入适配器存在：外部模型本身是
``.onnx`` 时，用仓库内 ``OnnxFrontend`` 解析成 IR 后走同一条导出路径。
"""

from __future__ import annotations

import fnmatch
import os
import time
from pathlib import Path

import numpy as np

from ..ir import Graph, Tensor
from ..ir.serialize import save_graph
from .manifest import ALIGN, MANIFEST_VERSION, align_up, save_manifest

FLOAT_DTYPES = {"float32", "float64", "float16", "bfloat16"}

# 这些算子的指定输入在 export_ir 时要求是编译期常量（不能变成 blob 动态输入）。
_CONST_INPUT_POS = {
    "Clip": (1, 2),
    "Reshape": (1,), "Transpose": (1,), "Slice": (1, 2, 3, 4),
    "Pad": (1, 2), "Resize": (1, 2, 3), "Gather": (1,),
    "Unsqueeze": (1,), "Squeeze": (1,),
    "ReduceMean": (1,), "ReduceSum": (1,), "ReduceMax": (1,),
    "ReduceMin": (1,), "ReduceProd": (1,), "ReduceL2": (1,),
    "QuantizeLinear": (1, 2), "DequantizeLinear": (1, 2),
    "TopK": (1,), "Tile": (1,), "Expand": (1,), "Range": (0, 1, 2),
    "Split": (1,), "ScatterND": (1, 2), "ScatterElements": (1, 2),
    "Softmax": (1,), "LogSoftmax": (1,), "OneHot": (1, 2),
}


def _compile_time_constant_names(graph: Graph) -> set[str]:
    names = set((getattr(graph, "meta", None) or {}).get("constant_weights") or ())
    names |= set(getattr(graph, "constants", None) or ())
    for op in graph.ops:
        for idx in _CONST_INPUT_POS.get(op.type, ()):
            if idx < len(op.inputs) and op.inputs[idx] in graph.weights:
                names.add(op.inputs[idx])
    return names


def device_precision(dtype: str, weight_dtype: str = "float16") -> str:
    """把模型语义 dtype 映射成 NPU blob 端口的 precision。

    与 IrExporter 的约定一致：所有浮点边界统一按 weight_dtype（默认 f16）。
    """
    d = str(dtype).replace("torch.", "")
    if d in FLOAT_DTYPES:
        return "f16" if weight_dtype == "float16" else "f32"
    if d in ("int32", "int64"):
        return "i32"
    if d in ("uint8",):
        return "u8"
    if d in ("int8",):
        return "i8"
    if d in ("bool", "boolean"):
        return "boolean"
    return "f16"


def _matches(name: str, patterns) -> bool:
    for pat in patterns or ():
        if pat == name or fnmatch.fnmatch(name, pat):
            return True
    return False


def _semantic_dtype(dtype: str) -> str:
    d = str(dtype).replace("torch.", "")
    return "float32" if d == "float64" else d


def _tensor_meta(t: Tensor, weight_dtype: str) -> dict:
    return {
        "name": t.name,
        "shape": [int(x) for x in t.shape],
        "dtype": _semantic_dtype(t.dtype),
        "source_dtype": str(t.dtype),
        "device_dtype": device_precision(str(t.dtype), weight_dtype),
    }


def build_dynamic_graph(
    graph: Graph,
    out_dir: str,
    name: str | None = None,
    weight_dtype: str = "float16",
    min_weight_elems: int = 1,
    keep_initializers=(),
    log=print,
    *,
    kind: str = "npux-dynamic",
    extra_metadata: dict | None = None,
    extract_int8: bool = False,
    softmax_div_min_key: int | None = None,
    native_source: str | None = None,
    native_names: set[str] | None = None,
    native_transform: str | None = None,
    native_format: str | None = None,
) -> dict:
    """导出一个原生 IR segment。

    默认写 ``<name>.blob + weights.bin + graph.json + manifest.json``（自包含 pack）。
    传 ``native_source``（G4）时只导出 blob + graph.json + 挂载型 manifest：
    权重不写 ``weights.bin``，运行时直接从该原生文件灌入共享 DRAM 池。
    """
    if weight_dtype not in ("float16", "float32"):
        raise ValueError(f"weight_dtype 只支持 float16/float32，收到 {weight_dtype!r}")
    t0 = time.perf_counter()
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    name = name or graph.name
    if not graph.inputs:
        raise ValueError(f"{name}: graph 没有用户输入")
    if not graph.outputs:
        raise ValueError(f"{name}: graph 没有输出")
    softmax_div_stats = None
    if softmax_div_min_key is not None:
        from ..ir.softmax_div import rewrite_softmax_matmul

        graph, softmax_div_stats = rewrite_softmax_matmul(
            graph, min_key_len=int(softmax_div_min_key), log=log,
        )
    np_dtype = np.float16 if weight_dtype == "float16" else np.float32

    input_meta = [_tensor_meta(t, weight_dtype) for t in graph.inputs]
    output_meta = [_tensor_meta(t, weight_dtype) for t in graph.outputs]

    write_pool = native_source is None
    extracted = []
    pool = bytearray() if write_pool else None
    pool_cursor = 0
    kept_weights = {}
    skipped = []
    const_names = _compile_time_constant_names(graph)
    int8_count = 0
    for wname, raw in graph.weights.items():
        arr = np.asarray(raw)
        # G4 挂载型：原文件里不存在的常量（如折叠产生的常量）留在图谱常量里
        if (not write_pool and native_names is not None
                and wname not in native_names):
            kept_weights[wname] = arr
            skipped.append(wname)
            continue
        if not np.issubdtype(arr.dtype, np.floating):
            if (extract_int8 and arr.dtype == np.int8 and wname not in const_names
                    and arr.size >= int(min_weight_elems)):
                w8 = np.ascontiguousarray(arr, dtype=np.int8)
                off = align_up(pool_cursor, ALIGN)
                nbytes8 = int(w8.nbytes)
                pool_cursor = off + nbytes8
                if pool is not None:
                    if off > len(pool):
                        pool.extend(b"\x00" * (off - len(pool)))
                    pool.extend(w8.tobytes())
                data_len = nbytes8
                extracted.append({
                    "name": wname,
                    "shape": [int(x) for x in arr.shape],
                    "offset": int(off),
                    "nbytes": int(data_len),
                    "dtype": "int8",
                    "source_dtype": str(arr.dtype).replace("torch.", ""),
                    "source_shape": [int(x) for x in arr.shape],
                })
                int8_count += 1
                continue
            kept_weights[wname] = arr
            continue
        if wname in const_names:
            kept_weights[wname] = arr
            continue
        if arr.size < int(min_weight_elems) or _matches(wname, keep_initializers):
            kept_weights[wname] = arr
            skipped.append(wname)
            continue
        w = np.ascontiguousarray(arr, dtype=np_dtype)
        if w.dtype == np.float16 and not np.all(np.isfinite(w)):
            log(f"[dyn] 警告：权重 {wname} 转 {weight_dtype} 后含非有限值")
        off = align_up(pool_cursor, ALIGN)
        nbytes_w = int(w.nbytes)
        pool_cursor = off + nbytes_w
        if pool is not None:
            if off > len(pool):
                pool.extend(b"\x00" * (off - len(pool)))
            pool.extend(w.tobytes())
        extracted.append({
            "name": wname,
            "shape": [int(x) for x in arr.shape],
            "offset": int(off),
            "nbytes": int(nbytes_w),
            "dtype": weight_dtype,
            "source_dtype": str(arr.dtype).replace("torch.", ""),
            "source_shape": [int(x) for x in arr.shape],
        })
    if not extracted:
        raise ValueError(f"{name}: 没有可抽取的浮点或 int8 权重")
    if write_pool:
        if len(pool) < ALIGN:
            pool.extend(b"\x00" * (ALIGN - len(pool)))
        pool_size = len(pool)
    else:
        pool_size = pool_cursor if pool_cursor >= ALIGN else ALIGN

    extracted_names = {w["name"] for w in extracted}
    # 抽出的权重要变成 blob 的动态输入；未被抽取的常量保留在 IR 常量表里。
    dyn_inputs = list(graph.inputs) + [
        Tensor(w["name"], tuple(w["shape"]), w["dtype"]) for w in extracted
    ]
    dyn_shapes = dict(graph.shapes)
    dyn_dtypes = dict(graph.dtypes)
    for w in extracted:
        dyn_shapes[w["name"]] = tuple(w["shape"])
        dyn_dtypes[w["name"]] = w["dtype"]
    fg = Graph(
        graph.name, dyn_inputs, list(graph.outputs), list(graph.ops),
        dict(kept_weights), dyn_shapes, dyn_dtypes,
    )

    # 保存原生 IR JSON（不含已抽进权重池的大权重，保留小常量/非浮点常量）。
    graph_path = os.path.join(out_dir, "graph.json")
    t_ser = time.perf_counter()
    save_graph(
        Graph(graph.name, list(graph.inputs), list(graph.outputs), list(graph.ops),
              dict(kept_weights), dict(graph.shapes), dict(graph.dtypes)),
        graph_path,
        include_weights=True,
    )
    t_extract = time.perf_counter() - t0
    log(
        f"[dyn] {name}: 抽取 {len(extracted)} 个权重（int8 {int8_count} 个） "
        f"({sum(w['nbytes'] for w in extracted)/1e6:.2f} MB, 池 {pool_size/1e6:.2f} MB"
        + ("" if write_pool else " [native 挂载，不写 weights.bin]")
        + f", 保留常量 {len(kept_weights)} 个), {t_extract:.2f}s"
    )

    # 编译无权重动态 blob（VCL 直编，不经 OpenVINO runtime）。
    from ..frontend.ir_export import export_ir
    from .. import vcl

    t1 = time.perf_counter()
    xml, wbin = export_ir(fg, weight_dtype=weight_dtype)
    ins = [
        vcl.TensorSpec(i, device_precision(str(t.dtype), weight_dtype), len(t.shape))
        for i, t in enumerate(fg.inputs)
    ]
    outs = [
        vcl.TensorSpec(i, device_precision(str(t.dtype), weight_dtype), len(t.shape))
        for i, t in enumerate(fg.outputs)
    ]
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    blob_path = os.path.join(out_dir, f"{name}.blob")
    tmp = blob_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, blob_path)
    t_compile = time.perf_counter() - t1

    if write_pool:
        pool_path = os.path.join(out_dir, "weights.bin")
        tmp = pool_path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(pool)
        os.replace(tmp, pool_path)

    metadata = {
        "source_format": "npux-ir",
        "num_nodes": len(graph.ops),
        "num_weights": len(extracted),
        "num_kept_initializers": len(kept_weights),
        "kept_small_or_excluded": skipped,
        "extract_s": round(t_extract, 3),
        "compile_s": round(t_compile, 3),
        "ir_layers": len(fg.ops),
        "ir_graph_file": "graph.json",
        "ir_graph_bytes": os.path.getsize(graph_path),
    }
    if int8_count:
        metadata["num_int8_weights"] = int8_count
    if softmax_div_stats is not None:
        metadata["softmax_div"] = softmax_div_stats
    if not write_pool:
        metadata["native_mount"] = True
        metadata["pool_written"] = False
    if extra_metadata:
        metadata.update(extra_metadata)

    native_desc = None
    if not write_pool:
        native_desc = {
            "path": os.path.abspath(native_source),
            "format": native_format or os.path.splitext(native_source)[1].lower().lstrip("."),
            "tensor_count": len(native_names) if native_names is not None else None,
            "transform": native_transform,
        }

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        "kind": kind,
        "align": ALIGN,
        "weight_dtype": weight_dtype,
        "pool": "weights.bin" if write_pool else None,
        "pool_bytes": int(pool_size),
        "total_weight_bytes": int(sum(w["nbytes"] for w in extracted)),
        "segments": [
            {
                "name": name,
                "blob": f"{name}.blob",
                "blob_bytes": len(blob),
                "inputs": input_meta,
                "outputs": output_meta,
                "weights": extracted,
                "lazy": False,
                # 自研 IR 图结构（JSON），CPU/GPU 回退执行器直接读取，不需要 ONNX。
                "ir": "graph.json",
                "ir_bytes": os.path.getsize(graph_path),
            }
        ],
        "metadata": metadata,
    }
    if native_desc is not None:
        manifest["native_source"] = native_desc
    manifest_path = os.path.join(out_dir, "manifest.json")
    save_manifest(manifest, manifest_path)
    log(
        f"[dyn] {name}: 编译完成 {len(blob)/1e6:.2f} MB blob, {t_compile:.2f}s → {manifest_path}"
    )
    return manifest


def build_dynamic_onnx(
    onnx_path: str,
    out_dir: str,
    name: str | None = None,
    weight_dtype: str = "float16",
    min_weight_elems: int = 1,
    keep_initializers=(),
    save_dynamic_onnx: bool = False,
    log=print,
    mount_native: bool = False,
) -> dict:
    """可选 ONNX 导入适配器：ONNX → NPUX IR → 动态 segment（不是运行依赖）。

    ``mount_native=True``（G4）：权重不从导出器重写 weights.bin，manifest 记
    ``native_source`` 指向原始 ONNX 文件，运行时直接读 initializer 缓冲灌共享池。
    """
    from ..frontend.onnx_frontend import OnnxFrontend

    onnx_path = os.path.abspath(onnx_path)
    graph = OnnxFrontend().load(onnx_path)
    meta = {
        "source_onnx": os.path.basename(onnx_path),
        "source_onnx_bytes": os.path.getsize(onnx_path),
        "dynamic_onnx": None,
    }
    native_names = None
    if mount_native:
        from .native_weights import NativeWeightSource

        src = NativeWeightSource(onnx_path)
        try:
            native_names = set(src.names)
        finally:
            src.close()
    return build_dynamic_graph(
        graph, out_dir, name=name or Path(onnx_path).stem,
        weight_dtype=weight_dtype, min_weight_elems=min_weight_elems,
        keep_initializers=keep_initializers, log=log,
        kind="onnx-dynamic", extra_metadata=meta,
        native_source=onnx_path if mount_native else None,
        native_names=native_names,
        native_format="onnx" if mount_native else None,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="ONNX → NPUX 动态 IR 权重 manifest/blob/pool")
    ap.add_argument("onnx")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--weight-dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--min-weight-elems", type=int, default=1)
    ap.add_argument("--keep", action="append", default=[], help="不抽取的权重名字/glob，可重复")
    a = ap.parse_args()
    build_dynamic_onnx(
        a.onnx, a.out_dir, name=a.name, weight_dtype=a.weight_dtype,
        min_weight_elems=a.min_weight_elems, keep_initializers=a.keep,
    )