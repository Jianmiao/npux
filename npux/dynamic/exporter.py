"""通用 ONNX → 动态权重 segment 导出器。

把一个 ONNX 模型里的浮点 initializer 全部转成 f16 graph input，编译出
"无权重" blob，并把 f16 权重按 256B 对齐写入 weights.bin 内存池快照。
运行期由 DynamicModelRuntime 把池内偏移绑到 blob 的权重输入。
"""

from __future__ import annotations

import fnmatch
import json
import os
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .manifest import ALIGN, MANIFEST_VERSION, align_up, save_manifest

ONNX_DTYPE = {
    1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32",
    7: "int64", 9: "bool", 10: "float16", 11: "float64", 12: "uint32", 13: "uint64",
    16: "bfloat16",
}
FLOAT_ONNX_TYPES = {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE, TensorProto.BFLOAT16}
FLOAT_DTYPES = {"float32", "float64", "float16", "bfloat16"}


def device_precision(dtype: str, weight_dtype: str = "float16") -> str:
    """把模型语义 dtype 映射成 NPU blob 端口的 precision。

    与 IrExporter 的约定一致：所有浮点边界统一按 weight_dtype（默认 f16）；
    int64 已被前端降成 int32，边界也是 i32。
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


def _value_info_meta(vi) -> dict:
    tt = vi.type.tensor_type
    dtype = ONNX_DTYPE.get(int(tt.elem_type), "float32")
    shape = []
    for d in tt.shape.dim:
        if d.HasField("dim_value") and int(d.dim_value) > 0:
            shape.append(int(d.dim_value))
        elif d.HasField("dim_param") and d.dim_param:
            raise ValueError(f"输入/输出 {vi.name!r} 含动态维度 {d.dim_param!r}，请先做 shape bucketing 固化")
        else:
            raise ValueError(f"输入/输出 {vi.name!r} 的 shape 未完全静态：{tt.shape}")
    if dtype == "float64":
        # 语义上对外仍报 float64 会误导调用方；前端也统一按 f32 落盘。
        semantic = "float32"
    else:
        semantic = dtype
    return {"name": vi.name, "shape": shape, "dtype": semantic, "source_dtype": dtype}


def _matches(name: str, patterns) -> bool:
    if not patterns:
        return False
    for pat in patterns:
        if pat == name or fnmatch.fnmatch(name, pat):
            return True
    return False


def build_dynamic_onnx(
    onnx_path: str,
    out_dir: str,
    name: str | None = None,
    weight_dtype: str = "float16",
    min_weight_elems: int = 1,
    keep_initializers=(),
    save_dynamic_onnx: bool = False,
    log=print,
) -> dict:
    """导出通用动态 ONNX segment。

    参数
    ----
    onnx_path: 源 ONNX（要求输入/输出 shape 完全静态）。
    out_dir: 产物目录；写入 <name>.blob、weights.bin、manifest.json。
    weight_dtype: "float16"（默认）或 "float32"。
    min_weight_elems: 小于该元素数的浮点 initializer 继续留在图里当常量。
    keep_initializers: 名字 / glob，命中的浮点 initializer 不抽出来（留给编译器）。
    save_dynamic_onnx: 是否把去掉权重后的 dynamic.onnx 也落盘（调试用）。
    """
    if weight_dtype not in ("float16", "float32"):
        raise ValueError(f"weight_dtype 只支持 float16/float32，收到 {weight_dtype!r}")
    t0 = time.perf_counter()
    onnx_path = os.path.abspath(onnx_path)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    name = name or Path(onnx_path).stem
    np_dtype = np.float16 if weight_dtype == "float16" else np.float32
    onnx_wtype = TensorProto.FLOAT16 if weight_dtype == "float16" else TensorProto.FLOAT

    model = onnx.load(onnx_path)
    g = model.graph
    init_names = {i.name for i in g.initializer}
    orig_inputs = [vi for vi in g.input if vi.name not in init_names]
    orig_outputs = list(g.output)
    input_meta = [_value_info_meta(vi) for vi in orig_inputs]
    output_meta = [_value_info_meta(vi) for vi in orig_outputs]
    if not input_meta:
        raise ValueError(f"{onnx_path}: graph 没有用户输入")
    if not output_meta:
        raise ValueError(f"{onnx_path}: graph 没有输出")

    extracted = []
    pool = bytearray()
    remaining = []
    skipped = []
    for init in g.initializer:
        is_float = int(init.data_type) in FLOAT_ONNX_TYPES
        if not is_float:
            remaining.append(init)
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < int(min_weight_elems) or _matches(init.name, keep_initializers):
            remaining.append(init)
            skipped.append(init.name)
            continue
        w = np.ascontiguousarray(arr, dtype=np_dtype)
        if w.dtype == np.float16 and not np.all(np.isfinite(w)):
            # 原始 f32 里可能有少量溢出成 inf 的值；不阻止导出，只提醒。
            log(f"[dyn] 警告：权重 {init.name} 转 {weight_dtype} 后含非有限值")
        off = align_up(len(pool), ALIGN)
        if off > len(pool):
            pool.extend(b"\x00" * (off - len(pool)))
        data = w.tobytes()
        pool.extend(data)
        extracted.append({
            "name": init.name,
            "shape": [int(x) for x in arr.shape],
            "offset": int(off),
            "nbytes": int(len(data)),
            "dtype": weight_dtype,
            "source_dtype": ONNX_DTYPE.get(int(init.data_type), "float32"),
            "source_shape": [int(x) for x in arr.shape],
        })
    if not extracted:
        raise ValueError(f"{onnx_path}: 没有可抽取的浮点 initializer")
    if len(pool) < ALIGN:
        pool.extend(b"\x00" * (ALIGN - len(pool)))

    extracted_names = {w["name"] for w in extracted}
    del g.initializer[:]
    g.initializer.extend(remaining)

    # 把抽取出的权重变成 graph input；若旧模型已把同名 initializer 写进
    # graph.input，就地改类型和 shape，避免出现重复输入名。
    existing = {vi.name: vi for vi in g.input}
    for w in extracted:
        vi = helper.make_tensor_value_info(w["name"], onnx_wtype, w["shape"])
        if w["name"] in existing:
            old = existing[w["name"]]
            old.CopyFrom(vi)
        else:
            g.input.append(vi)

    if save_dynamic_onnx:
        dyn_path = os.path.join(out_dir, "dynamic.onnx")
        onnx.save(model, dyn_path)
    else:
        dyn_path = None

    # 校验图结构（主要是新增 graph input 后名字/类型无重复冲突）。
    try:
        onnx.checker.check_model(model)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{onnx_path}: 转成动态图后 ONNX checker 失败：{e}") from e

    t_extract = time.perf_counter() - t0
    log(
        f"[dyn] {name}: 抽取 {len(extracted)} 个浮点权重 "
        f"({sum(w['nbytes'] for w in extracted)/1e6:.2f} MB, 池 {len(pool)/1e6:.2f} MB, "
        f"保留常量 {len(remaining)} 个, 小权重/排除 {len(skipped)} 个), {t_extract:.2f}s"
    )

    # 编译无权重动态 blob。
    from ..frontend.ir_export import export_ir
    from ..frontend.onnx_frontend import OnnxFrontend
    from .. import vcl

    t1 = time.perf_counter()
    fg = OnnxFrontend().load_proto(model, name=os.path.basename(onnx_path), fold=True)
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

    for meta in input_meta + output_meta:
        meta["device_dtype"] = device_precision(meta["dtype"], weight_dtype)

    pool_path = os.path.join(out_dir, "weights.bin")
    tmp = pool_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(pool)
    os.replace(tmp, pool_path)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "name": name,
        "kind": "onnx-dynamic",
        "align": ALIGN,
        "weight_dtype": weight_dtype,
        "pool": "weights.bin",
        "pool_bytes": len(pool),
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
                # 保留源 ONNX 路径；build_weightpack 会按需把它复制进包的 onnx/ 目录，
                # 供 GPU/CPU OnnxSegmentExecutor 做跨设备执行与回退。
                "onnx": onnx_path,
                "onnx_bytes": os.path.getsize(onnx_path),
            }
        ],
        "metadata": {
            "source_onnx": os.path.basename(onnx_path),
            "source_onnx_bytes": os.path.getsize(onnx_path),
            "dynamic_onnx": os.path.basename(dyn_path) if dyn_path else None,
            "num_nodes": len(g.node),
            "num_weights": len(extracted),
            "num_kept_initializers": len(remaining),
            "kept_small_or_excluded": skipped,
            "extract_s": round(t_extract, 3),
            "compile_s": round(t_compile, 3),
            "ir_layers": len(fg.ops),
        },
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    save_manifest(manifest, manifest_path)
    log(
        f"[dyn] {name}: 编译完成 {len(blob)/1e6:.2f} MB blob, {t_compile:.2f}s → {manifest_path}"
    )
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="ONNX → 通用动态权重 manifest/blob/pool")
    ap.add_argument("onnx")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--weight-dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--min-weight-elems", type=int, default=1)
    ap.add_argument("--keep", action="append", default=[], help="不抽取的 initializer 名字/glob，可重复")
    ap.add_argument("--save-dynamic-onnx", action="store_true")
    args = ap.parse_args()
    build_dynamic_onnx(
        args.onnx,
        args.out_dir,
        name=args.name,
        weight_dtype=args.weight_dtype,
        min_weight_elems=args.min_weight_elems,
        keep_initializers=args.keep,
        save_dynamic_onnx=args.save_dynamic_onnx,
    )