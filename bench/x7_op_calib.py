"""X7 新增算子标定：把 X7 的 ATen lowering 新用到的 IR 算子逐个送编译器和 QueryNetwork。

口径与 S2/S3 一致：QueryNetwork 先问「能不能落 NPU」，再真编译一次确认
「能不能出 blob」。两个都过才写 ``query_ok``，避免拿假阳性污染能力表。

跑法：
    .\\.venv\\Scripts\\python.exe bench\\x7_op_calib.py
    .\\.venv\\Scripts\\python.exe bench\\x7_op_calib.py --json bench\\x7_op_calib.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from npux.ir import GraphBuilder  # noqa: E402

SHAPE4 = (1, 8, 4, 4)
SHAPE2 = (1, 16)


def _axes(gb, vals, name="axes"):
    gb.add_weight(name, np.asarray(vals, dtype=np.int64))
    return name


# 每个 case: ir_type -> (输入 shape, 构图函数(gb, x) -> 输出名)
CASES = {}


def case(ir_type, shape):
    def deco(fn):
        CASES[ir_type] = (tuple(shape), fn)
        return fn

    return deco


@case("HardSwish", (1, 8))
def _(gb, x):
    gb.add_op("HardSwish", [x], ["y"])
    return "y"


@case("HardSigmoid", (1, 8))
def _(gb, x):
    gb.add_op("HardSigmoid", [x], ["y"], alpha=1.0 / 6.0, beta=0.5)
    return "y"


@case("LeakyRelu", (1, 8))
def _(gb, x):
    gb.add_op("LeakyRelu", [x], ["y"], alpha=0.01)
    return "y"


@case("Elu", (1, 8))
def _(gb, x):
    gb.add_op("Elu", [x], ["y"], alpha=1.0)
    return "y"


@case("Selu", (1, 8))
def _(gb, x):
    gb.add_op("Selu", [x], ["y"], alpha=1.6732632423543772, gamma=1.0507009873554805)
    return "y"


@case("Log", (1, 8))
def _(gb, x):
    gb.add_op("Log", [x], ["y"])
    return "y"


@case("Floor", (1, 8))
def _(gb, x):
    gb.add_op("Floor", [x], ["y"])
    return "y"


@case("Ceil", (1, 8))
def _(gb, x):
    gb.add_op("Ceil", [x], ["y"])
    return "y"


@case("ReduceSum", SHAPE2)
def _(gb, x):
    ax = _axes(gb, [1])
    gb.add_op("ReduceSum", [x, ax], ["y"], keep_dims=True)
    return "y"


@case("ReduceMax", SHAPE2)
def _(gb, x):
    ax = _axes(gb, [1])
    gb.add_op("ReduceMax", [x, ax], ["y"], keep_dims=True)
    return "y"


@case("ReduceMin", SHAPE2)
def _(gb, x):
    ax = _axes(gb, [1])
    gb.add_op("ReduceMin", [x, ax], ["y"], keep_dims=True)
    return "y"


@case("ReduceL2", SHAPE2)
def _(gb, x):
    ax = _axes(gb, [1])
    gb.add_op("ReduceL2", [x, ax], ["y"], keep_dims=True)
    return "y"


@case("InstanceNormalization", SHAPE4)
def _(gb, x):
    gb.add_weight("scale", np.ones(8, dtype=np.float16))
    gb.add_weight("bias", np.zeros(8, dtype=np.float16))
    gb.add_op("InstanceNormalization", [x, "scale", "bias"], ["y"], epsilon=1e-5)
    return "y"


@case("ConvTranspose", SHAPE4)
def _(gb, x):
    # torch ConvTranspose2d 权重布局 (in_c, out_c/groups, kH, kW) = (8, 8, 3, 3)
    w = np.random.RandomState(0).randn(8, 8, 3, 3).astype(np.float16) * 0.05
    gb.add_weight("w", w)
    gb.add_op("ConvTranspose", [x, "w"], ["y"],
              strides=[2, 2], pads_begin=[1, 1], pads_end=[1, 1],
              dilations=[1, 1], group=1, auto_pad="explicit")
    return "y"


@case("Reciprocal", (1, 8))
def _(gb, x):
    gb.add_op("Reciprocal", [x], ["y"])
    return "y"


@case("LogSoftmax", (1, 8))
def _(gb, x):
    gb.add_op("LogSoftmax", [x], ["y"], axis=1)
    return "y"


@case("GatherElements", (1, 8))
def _(gb, x):
    idx = np.zeros((1, 2), dtype=np.int32)
    gb.add_weight("idx", idx)
    gb.add_op("GatherElements", [x, "idx"], ["y"], axis=1)
    return "y", (1, 2)


@case("ScatterND", (1, 2, 1, 8, 8))
def _(gb, x):
    # 模拟 GatedDeltaNet 的 `attn[..., i, :] = row`：5D 张量沿 dim3 整行写回
    idx = np.zeros((1, 2, 1, 8, 5), dtype=np.int64)
    for h in range(2):
        for k in range(8):
            idx[0, h, 0, k, :] = [0, h, 0, 5, k]
    upd = np.ones((1, 2, 1, 8), dtype=np.float16) * np.float16(0.25)
    gb.add_weight("idx", idx)
    gb.add_weight("upd", upd)
    gb.add_op("ScatterND", [x, "idx", "upd"], ["y"])
    return "y"


# --- X13 批次 A：统计 / 取整 / 三角 / TopK 家族的 IR 算子 ---

@case("Round", (1, 8))
def _(gb, x):
    gb.add_op("Round", [x], ["y"])
    return "y"


@case("Max", (1, 8))
def _(gb, x):
    other = np.zeros((1, 8), dtype=np.float16)
    gb.add_weight("other", other)
    gb.add_op("Max", [x, "other"], ["y"])
    return "y"


@case("Min", (1, 8))
def _(gb, x):
    other = np.zeros((1, 8), dtype=np.float16)
    gb.add_weight("other", other)
    gb.add_op("Min", [x, "other"], ["y"])
    return "y"


@case("ReduceProd", (1, 16))
def _(gb, x):
    ax = _axes(gb, [1])
    gb.add_op("ReduceProd", [x, ax], ["y"], keep_dims=True)
    return "y"


@case("Trilu", (1, 4, 4))
def _(gb, x):
    k = np.asarray(0, dtype=np.int64).reshape(())
    gb.add_weight("k", k)
    gb.add_op("Trilu", [x, "k"], ["y"], upper=1)
    return "y"


@case("ArgMax", (1, 16))
def _(gb, x):
    k = np.asarray(1, dtype=np.int64).reshape(())
    gb.add_weight("k", k)
    gb.add_op("TopK", [x, "k"], ["values", "indices"],
              axis=1, mode="max", sort="value", index_element_type="i32", stable=False)
    return "indices", (1, 1), "int32"


@case("TopK", (1, 16))
def _(gb, x):
    k = np.asarray(2, dtype=np.int64).reshape(())
    gb.add_weight("k", k)
    gb.add_op("TopK", [x, "k"], ["values", "indices"],
              axis=1, mode="max", sort="value", index_element_type="i32", stable=False)
    # indices 只声明形状、不挂成图输出（标定只看 values 这条路）
    gb.set_shape("indices", (1, 2), dtype="int32")
    return "values", (1, 2)


@case("Tile", (1, 8))
def _(gb, x):
    rp = np.asarray([1, 2], dtype=np.int64)
    gb.add_weight("reps", rp)
    gb.add_op("Tile", [x, "reps"], ["y"])
    return "y", (1, 16)


def _build(ir_type):
    shape, fn = CASES[ir_type]
    gb = GraphBuilder(f"x7_calib_{ir_type.lower()}")
    x = gb.add_input("x", shape, dtype="float16")
    out = fn(gb, x.name)
    out_dtype = "float16"
    if isinstance(out, tuple):
        if len(out) >= 3:  # 输出 dtype 与输入不同（ArgMax/TopK 的索引是 i32）
            out, out_shape, out_dtype = out[0], out[1], out[2]
        else:
            out, out_shape = out
    else:
        out_shape = shape
    # 所有用例统一由这里挂图输出：多输出算子（TopK）只在用例里额外声明形状
    gb.set_shape(out, out_shape, dtype=out_dtype)
    gb.add_output(out, out_shape, dtype=out_dtype)
    return gb.build(), tuple(out_shape), out_dtype


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join("bench", "x7_op_calib.json"))
    ap.add_argument("--only", default=None, help="只标定一个 IR 算子")
    ap.add_argument("--no-compile", action="store_true", help="只跑 QueryNetwork，不出 blob")
    args = ap.parse_args()

    from npux.backends.npu import NpuBackend
    from npux.frontend.ir_export import export_ir
    from npux import vcl

    backend = NpuBackend()
    if not backend.available():
        print(f"X7 CALIB: NPU 不可用（{getattr(backend, '_err', None)}）")
        return 2
    compiler = vcl.Compiler()

    names = [args.only] if args.only else list(CASES)
    results = {}
    for ir_type in names:
        if ir_type not in CASES:
            print(f"[SKIP] {ir_type}: 未登记标定用例")
            continue
        shape = CASES[ir_type][0]
        rank = len(shape)
        rec = {"query_ok": False, "compile_ok": False, "ir_ops": [ir_type],
               "input_shape": list(shape)}
        try:
            graph, out_shape, out_dtype = _build(ir_type)
            xml, wbin = export_ir(graph, weight_dtype="float16")
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"export: {type(exc).__name__}: {exc}"
            results[ir_type] = rec
            print(f"[EXPORT_FAIL] {ir_type:22s} {rec['error'][:110]}")
            continue
        ins = [vcl.TensorSpec(0, "f16", rank)]
        outs = [vcl.TensorSpec(0, "i32" if out_dtype == "int32" else "f16", len(out_shape))]
        try:
            layers = compiler.query_network(xml, wbin, ins, outs)
            rec["query_ok"] = bool(layers)
            rec["n_layers"] = len(layers)
            rec["layers"] = layers[:12]
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"query: {type(exc).__name__}: {exc}"
            results[ir_type] = rec
            print(f"[QUERY_FAIL ] {ir_type:22s} {rec['error'][:110]}")
            continue
        if rec["query_ok"] and not args.no_compile:
            try:
                blob = compiler.compile(xml, wbin, ins, outs)
                rec["compile_ok"] = bool(blob)
                rec["blob_bytes"] = len(blob)
            except Exception as exc:  # noqa: BLE001
                rec["compile_error"] = f"{type(exc).__name__}: {exc}"[:400]
        ok = rec["query_ok"] and (rec["compile_ok"] or args.no_compile)
        rec["ok"] = bool(ok)
        results[ir_type] = rec
        tag = "OK  " if ok else "FAIL"
        extra = "" if ok else (" " + str(rec.get("compile_error") or rec.get("error") or "")[:110])
        print(f"[{tag}] {ir_type:22s} query={rec['query_ok']} "
              f"compile={rec['compile_ok']}{extra}")

    out = os.path.abspath(args.json)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    ok_n = sum(1 for r in results.values() if r.get("ok"))
    print(f"\nX7 CALIB ops={len(results)} ok={ok_n} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())