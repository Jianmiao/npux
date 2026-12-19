"""X60 多目标能力表标定：4000 / 5010 / 5020 / 3720。

对统一的最小 IR 探针集逐个目标跑：
    QueryNetwork（能不能落 NPU） + 真编译（能不能出 blob）
两个都过才记 ``ok=True``，结果落 ``docs/x60_target_capability.json``，
作为 ``NpuBackend.supports`` 的分目标能力表。

探针来源：X7 标定的 26 个 IR 算子（复刻 x7_op_calib.CASES）+ S2/S3 核心算子
（Abs/Add/Conv/MatMul/...）+ 少量激活（Silu/Softplus/Softsign）。
Shape 在 IR 导出阶段会被常量折叠成常量输出，没有独立层，不参与标定。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\x60_target_capability.py
    .\\.venv\\Scripts\\python.exe bench\\x60_target_capability.py --targets 3720
    .\\.venv\\Scripts\\python.exe bench\\x60_target_capability.py --no-compile
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
BENCH = os.path.dirname(os.path.abspath(__file__))
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)

from npux import vcl  # noqa: E402
from npux.frontend.ir_export import export_ir  # noqa: E402
from npux.ir import GraphBuilder  # noqa: E402
import x7_op_calib  # noqa: E402

ALL_TARGETS = ("3720", "4000", "5010", "5020")
SHAPE2 = (1, 16)
SHAPE4 = (1, 8, 4, 4)


def _w(gb, name, arr):
    gb.add_weight(name, np.asarray(arr))
    return name


def _extra(op_type, shape):
    def deco(fn):
        EXTRA_CASES[op_type] = (tuple(shape), fn)
        return fn

    return deco


EXTRA_CASES = {}


@_extra("Abs", (1, 8))
def _(gb, x):
    gb.add_op("Abs", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Add", (1, 8))
def _(gb, x):
    _w(gb, "other", np.arange(8, dtype=np.float16).reshape(1, 8) * np.float16(0.125))
    gb.add_op("Add", [x, "other"], ["y"])
    return "y", (1, 8), "float16"


@_extra("Sub", (1, 8))
def _(gb, x):
    _w(gb, "other", np.ones((1, 8), dtype=np.float16))
    gb.add_op("Sub", [x, "other"], ["y"])
    return "y", (1, 8), "float16"


@_extra("Mul", (1, 8))
def _(gb, x):
    _w(gb, "other", np.ones((1, 8), dtype=np.float16) * np.float16(2.0))
    gb.add_op("Mul", [x, "other"], ["y"])
    return "y", (1, 8), "float16"


@_extra("Div", (1, 8))
def _(gb, x):
    _w(gb, "other", np.ones((1, 8), dtype=np.float16) * np.float16(2.0))
    gb.add_op("Div", [x, "other"], ["y"])
    return "y", (1, 8), "float16"


@_extra("Pow", (1, 8))
def _(gb, x):
    _w(gb, "other", np.ones((1, 8), dtype=np.float16) * np.float16(2.0))
    gb.add_op("Pow", [x, "other"], ["y"])
    return "y", (1, 8), "float16"


@_extra("Mod", (1, 8))
def _(gb, x):
    _w(gb, "other", np.ones((1, 8), dtype=np.float16) * np.float16(2.0))
    gb.add_op("Mod", [x, "other"], ["y"], fmod=0)
    return "y", (1, 8), "float16"


@_extra("Clip", (1, 8))
def _(gb, x):
    gb.add_op("Clip", [x], ["y"], min=-1.0, max=1.0)
    return "y", (1, 8), "float16"


@_extra("Relu", (1, 8))
def _(gb, x):
    gb.add_op("Relu", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Sigmoid", (1, 8))
def _(gb, x):
    gb.add_op("Sigmoid", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Tanh", (1, 8))
def _(gb, x):
    gb.add_op("Tanh", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Exp", (1, 8))
def _(gb, x):
    gb.add_op("Exp", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Erf", (1, 8))
def _(gb, x):
    gb.add_op("Erf", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Sqrt", (1, 8))
def _(gb, x):
    gb.add_op("Sqrt", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Neg", (1, 8))
def _(gb, x):
    gb.add_op("Neg", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Identity", (1, 8))
def _(gb, x):
    gb.add_op("Identity", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Silu", (1, 8))
def _(gb, x):
    gb.add_op("Silu", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Softplus", (1, 8))
def _(gb, x):
    gb.add_op("Softplus", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Softsign", (1, 8))
def _(gb, x):
    gb.add_op("Softsign", [x], ["y"])
    return "y", (1, 8), "float16"


@_extra("Softmax", (1, 8))
def _(gb, x):
    gb.add_op("Softmax", [x], ["y"], axis=1)
    return "y", (1, 8), "float16"


@_extra("Cast", (1, 8))
def _(gb, x):
    gb.add_op("Cast", [x], ["y"], to=10)
    return "y", (1, 8), "float16"


@_extra("ReduceMean", SHAPE2)
def _(gb, x):
    _w(gb, "axes", np.asarray([1], dtype=np.int64))
    gb.add_op("ReduceMean", [x, "axes"], ["y"], keepdims=1)
    return "y", (1, 1), "float16"


@_extra("AveragePool", SHAPE4)
def _(gb, x):
    gb.add_op("AveragePool", [x], ["y"], kernel_shape=[2, 2], strides=[2, 2],
              pads=[0, 0, 0, 0], count_include_pad=0)
    return "y", (1, 8, 2, 2), "float16"


@_extra("MaxPool", SHAPE4)
def _(gb, x):
    gb.add_op("MaxPool", [x], ["y"], kernel_shape=[2, 2], strides=[2, 2],
              pads=[0, 0, 0, 0])
    return "y", (1, 8, 2, 2), "float16"


@_extra("GlobalAveragePool", SHAPE4)
def _(gb, x):
    gb.add_op("GlobalAveragePool", [x], ["y"])
    return "y", (1, 8, 1, 1), "float16"


@_extra("Flatten", SHAPE4)
def _(gb, x):
    gb.add_op("Flatten", [x], ["y"])
    return "y", (1, 128), "float16"


@_extra("Conv", SHAPE4)
def _(gb, x):
    w = (np.random.RandomState(0).randn(8, 8, 3, 3) * 0.05).astype(np.float16)
    _w(gb, "w", w)
    gb.add_op("Conv", [x, "w"], ["y"], strides=[1, 1], pads=[1, 1, 1, 1],
              dilations=[1, 1], kernel_shape=[3, 3], group=1, auto_pad="NOTSET")
    return "y", SHAPE4, "float16"


@_extra("BatchNormalization", SHAPE4)
def _(gb, x):
    _w(gb, "gamma", np.ones(8, dtype=np.float16))
    _w(gb, "beta", np.zeros(8, dtype=np.float16))
    _w(gb, "mean", np.zeros(8, dtype=np.float16))
    _w(gb, "var", np.ones(8, dtype=np.float16))
    gb.add_op("BatchNormalization", [x, "gamma", "beta", "mean", "var"], ["y"], epsilon=1e-5)
    return "y", SHAPE4, "float16"


@_extra("GroupNormalization", SHAPE4)
def _(gb, x):
    _w(gb, "scale", np.ones(8, dtype=np.float16))
    _w(gb, "bias", np.zeros(8, dtype=np.float16))
    gb.add_op("GroupNormalization", [x, "scale", "bias"], ["y"],
              num_groups=2, epsilon=1e-5)
    return "y", SHAPE4, "float16"


@_extra("LayerNormalization", (1, 8))
def _(gb, x):
    _w(gb, "scale", np.ones(8, dtype=np.float16))
    _w(gb, "bias", np.zeros(8, dtype=np.float16))
    gb.add_op("LayerNormalization", [x, "scale", "bias"], ["y"], axis=-1, epsilon=1e-5)
    return "y", (1, 8), "float16"


@_extra("MatMul", (1, 8))
def _(gb, x):
    w = (np.random.RandomState(1).randn(8, 8) * 0.1).astype(np.float16)
    _w(gb, "w", w)
    gb.add_op("MatMul", [x, "w"], ["y"], transA=0, transB=0)
    return "y", (1, 8), "float16"


@_extra("Gemm", (1, 8))
def _(gb, x):
    w = (np.random.RandomState(2).randn(8, 8) * 0.1).astype(np.float16)
    _w(gb, "w", w)
    gb.add_op("Gemm", [x, "w"], ["y"], transA=0, transB=0, alpha=1.0, beta=1.0)
    return "y", (1, 8), "float16"


@_extra("Concat", (1, 8))
def _(gb, x):
    _w(gb, "other", np.ones((1, 8), dtype=np.float16))
    gb.add_op("Concat", [x, "other"], ["y"], axis=1)
    return "y", (1, 16), "float16"


@_extra("Transpose", SHAPE4)
def _(gb, x):
    gb.add_op("Transpose", [x], ["y"], perm=[0, 1, 3, 2])
    return "y", SHAPE4, "float16"


@_extra("Reshape", (1, 8))
def _(gb, x):
    _w(gb, "shape", np.asarray([4, 2], dtype=np.int64))
    gb.add_op("Reshape", [x, "shape"], ["y"])
    return "y", (4, 2), "float16"


@_extra("Squeeze", (1, 8, 1))
def _(gb, x):
    gb.add_op("Squeeze", [x], ["y"], axes=[2])
    return "y", (1, 8), "float16"


@_extra("Unsqueeze", (1, 8))
def _(gb, x):
    gb.add_op("Unsqueeze", [x], ["y"], axes=[2])
    return "y", (1, 8, 1), "float16"


@_extra("Slice", (1, 8))
def _(gb, x):
    _w(gb, "starts", np.asarray([1], dtype=np.int64))
    _w(gb, "ends", np.asarray([5], dtype=np.int64))
    _w(gb, "axes", np.asarray([1], dtype=np.int64))
    _w(gb, "steps", np.asarray([1], dtype=np.int64))
    gb.add_op("Slice", [x, "starts", "ends", "axes", "steps"], ["y"])
    return "y", (1, 4), "float16"


@_extra("Gather", (1, 8))
def _(gb, x):
    _w(gb, "idx", np.zeros((1, 2), dtype=np.int32))
    gb.add_op("Gather", [x, "idx"], ["y"], axis=1, batch_dims=0)
    return "y", (1, 2), "float16"


@_extra("Expand", (1, 8))
def _(gb, x):
    _w(gb, "shape", np.asarray([1, 2, 8], dtype=np.int64))
    gb.add_op("Expand", [x, "shape"], ["y"], shape=(1, 2, 8))
    return "y", (1, 2, 8), "float16"


@_extra("Pad", (1, 8))
def _(gb, x):
    _w(gb, "pads", np.asarray([0, 1, 0, 1], dtype=np.int64))
    gb.add_op("Pad", [x, "pads"], ["y"], mode="constant", value=0.0)
    return "y", (1, 10), "float16"


@_extra("Resize", SHAPE4)
def _(gb, x):
    _w(gb, "scales", np.asarray([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    gb.add_op("Resize", [x, "scales"], ["y"], mode="nearest",
              coordinate_transformation_mode="half_pixel",
              nearest_mode="round_prefer_floor")
    return "y", (1, 8, 8, 8), "float16"


def _build_extra(op_type):
    shape, fn = EXTRA_CASES[op_type]
    gb = GraphBuilder(f"x60_calib_{op_type.lower()}")
    x = gb.add_input("x", shape, dtype="float16")
    out, out_shape, out_dtype = fn(gb, x.name)
    gb.set_shape(out, out_shape, dtype=out_dtype)
    gb.add_output(out, out_shape, dtype=out_dtype)
    return gb.build(), tuple(out_shape), out_dtype


def _build(op_type):
    if op_type in EXTRA_CASES:
        return _build_extra(op_type)
    return x7_op_calib._build(op_type)


def _case_set():
    return sorted(set(x7_op_calib.CASES) | set(EXTRA_CASES))


def _probe_target(platform, ops, compiler, do_compile=True):
    out = {}
    for op in ops:
        rec = {"query_ok": False, "compile_ok": False, "ir_ops": [op]}
        try:
            graph, out_shape, out_dtype = _build(op)
            xml, wbin = export_ir(graph, weight_dtype="float16")
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"export: {type(exc).__name__}: {exc}"
            out[op] = rec
            print(f"  [EXPORT_FAIL] {op:24s} {rec['error'][:100]}")
            continue
        rank = len(graph.inputs[0].shape)
        ins = [vcl.TensorSpec(0, "f16", rank)]
        outs = [vcl.TensorSpec(0, "i32" if out_dtype == "int32" else "f16", len(out_shape))]
        try:
            layers = compiler.query_network(xml, wbin, ins, outs)
            rec["query_ok"] = bool(layers)
            rec["n_layers"] = len(layers)
            rec["layers"] = layers[:12]
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"query: {type(exc).__name__}: {exc}"
            out[op] = rec
            print(f"  [QUERY_FAIL ] {op:24s} {rec['error'][:100]}")
            continue
        if rec["query_ok"] and do_compile:
            try:
                blob = compiler.compile(xml, wbin, ins, outs)
                rec["compile_ok"] = bool(blob)
                rec["blob_bytes"] = len(blob)
            except Exception as exc:  # noqa: BLE001
                rec["compile_error"] = f"{type(exc).__name__}: {exc}"[:500]
        rec["ok"] = bool(rec["query_ok"] and (rec["compile_ok"] or not do_compile))
        out[op] = rec
        tag = "OK  " if rec["ok"] else "FAIL"
        extra = "" if rec["ok"] else (" " + str(rec.get("compile_error") or rec.get("error") or "")[:90])
        print(f"  [{tag}] {platform} {op:24s} q={rec['query_ok']} c={rec['compile_ok']}{extra}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(ROOT, "docs", "x60_target_capability.json"))
    ap.add_argument("--targets", default=",".join(ALL_TARGETS),
                    help="逗号分隔的目标平台号，默认全部 3720,4000,5010,5020")
    ap.add_argument("--only", default=None, help="只标定一个 IR 算子")
    ap.add_argument("--no-compile", action="store_true", help="只跑 QueryNetwork，不出 blob")
    args = ap.parse_args()

    from npux.targets import parse_target

    ops = [args.only] if args.only else _case_set()
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    data = {}
    if os.path.exists(args.json):
        try:
            with open(args.json, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:  # noqa: BLE001
            data = {}
    data.setdefault("schema", 1)
    data.setdefault("targets", {})
    data["op_set"] = _case_set()
    data["updated"] = _dt.datetime.now().isoformat(timespec="seconds")

    for platform in targets:
        t0 = time.time()
        t = parse_target(platform)
        print(f"\n=== X60 capability target {t.platform} ({t.name}, device=0x{t.device_id:04x}, tiles={t.tiles}) ===")
        compiler = vcl.Compiler(target=t)
        ops_rec = _probe_target(t.platform, ops, compiler, do_compile=not args.no_compile)
        if args.only and t.platform in data["targets"]:
            old = data["targets"][t.platform].get("ops", {})
            old.update(ops_rec)
            ops_rec = old
        supported = sorted(k for k, v in ops_rec.items() if v.get("ok"))
        failed = sorted(k for k, v in ops_rec.items() if not v.get("ok"))
        data["targets"][t.platform] = {
            "name": t.name,
            "device_id": f"0x{t.device_id:04x}",
            "tiles": t.tiles,
            "compiler": {
                "id": compiler.info.id,
                "version": list(compiler.info.version),
                "vcl_api": list(compiler.info.vcl_api),
                "supported_opsets": compiler.info.supported_opsets,
            },
            "mode": "query+compile" if not args.no_compile else "query-only",
            "elapsed_s": round(time.time() - t0, 2),
            "op_count": len(ops_rec),
            "supported_count": len(supported),
            "failed_count": len(failed),
            "supported": supported,
            "failed": failed,
            "ops": dict(sorted(ops_rec.items())),
        }
        print(f"--- {t.platform}: supported={len(supported)} failed={len(failed)} in {time.time()-t0:.1f}s")

    # 跨目标差异摘要
    calibrated = [p for p in targets if p in data["targets"]]
    if calibrated:
        base = "3720" if "3720" in calibrated else calibrated[0]
        base_ops = data["targets"][base]["ops"]
        diff = {}
        for p in calibrated:
            if p == base:
                continue
            cur = data["targets"][p]["ops"]
            diff[f"{base}->{p}"] = {
                "only_in_base": sorted(k for k in base_ops if base_ops[k].get("ok") and not cur.get(k, {}).get("ok")),
                "only_in_target": sorted(k for k in cur if cur[k].get("ok") and not base_ops.get(k, {}).get("ok")),
            }
        data["diffs_vs_3720"] = diff

    os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\nX60 capability -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())