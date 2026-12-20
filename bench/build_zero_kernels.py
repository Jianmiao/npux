"""开发期预编译 NPUX 零编译运行时通用算子内核库。

只在开发/打包阶段运行，产物是 ``artifacts/zero_kernels/`` 下的 blob 与 manifest。
用户侧 ``npux.zero_runtime`` 只读 manifest + blob，绝不 import vcl、绝不调用编译器。

用法：
    .\\.venv\\Scripts\\python.exe bench\\build_zero_kernels.py
    .\\.venv\\Scripts\\python.exe bench\\build_zero_kernels.py --out D:\\kernels --platform 3720
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from npux.backends.npu import NpuBackend  # noqa: E402  (开发期才允许依赖编译链路)
from npux.ir import GraphBuilder  # noqa: E402

VEC = 64
K = 64
N = 64
M_TILE = 1024  # 多行 linear 内核：一次最多 1024 行，摊薄单次命令开销（实机约 0.7ms/次）
EVEC = 1024    # 逐元素一元/二元内核向量宽度：一次处理 1024 个元素，摊薄命令开销


def _linear(gb):
    gb.add_input("x", (1, VEC), "float32")
    gb.add_input("w", (K, N), "float32")
    gb.add_input("b", (1, VEC), "float32")
    gb.set_shape("h", (1, VEC), "float32")
    gb.add_op("MatMul", ["x", "w"], ["h"])
    gb.set_shape("y", (1, VEC), "float32")
    gb.add_op("Add", ["h", "b"], ["y"])
    gb.add_output("y", (1, VEC), "float32")


def _linear_mtile(gb):
    # 固定 1024 行 tile：权重/偏置仍是运行期端口，任意权重不重编。
    gb.add_input("x", (M_TILE, VEC), "float32")
    gb.add_input("w", (K, N), "float32")
    gb.add_input("b", (M_TILE, VEC), "float32")
    gb.set_shape("h", (M_TILE, VEC), "float32")
    gb.add_op("MatMul", ["x", "w"], ["h"])
    gb.set_shape("y", (M_TILE, VEC), "float32")
    gb.add_op("Add", ["h", "b"], ["y"])
    gb.add_output("y", (M_TILE, VEC), "float32")


def _binary(op):
    def build(gb):
        gb.add_input("a", (1, EVEC), "float32")
        gb.add_input("b", (1, EVEC), "float32")
        gb.set_shape("y", (1, EVEC), "float32")
        gb.add_op(op, ["a", "b"], ["y"])
        gb.add_output("y", (1, EVEC), "float32")
    return build


def _unary(op, **attrs):
    def build(gb):
        gb.add_input("x", (1, EVEC), "float32")
        gb.set_shape("y", (1, EVEC), "float32")
        gb.add_op(op, ["x"], ["y"], **attrs)
        gb.add_output("y", (1, EVEC), "float32")
    return build


def _softmax(gb):
    gb.add_input("x", (1, VEC), "float32")
    gb.set_shape("y", (1, VEC), "float32")
    gb.add_op("Softmax", ["x"], ["y"], axis=1)
    gb.add_output("y", (1, VEC), "float32")


def _layernorm(gb):
    gb.add_input("x", (1, VEC), "float32")
    gb.add_input("scale", (VEC,), "float32")
    gb.add_input("bias", (VEC,), "float32")
    gb.set_shape("y", (1, VEC), "float32")
    gb.add_op("LayerNormalization", ["x", "scale", "bias"], ["y"],
              axis=-1, epsilon=1e-5)
    gb.add_output("y", (1, VEC), "float32")


def _reduce_chunk(op):
    def build(gb):
        gb.add_input("x", (1, VEC), "float32")
        gb.set_shape("y", (1, 1), "float32")
        gb.add_op(op, ["x"], ["y"], axes=[1], keepdims=1)
        gb.add_output("y", (1, 1), "float32")
    return build


def _affine(gb):
    # 64 宽 tile 的 y = x * scale + bias；scale/bias 都是运行期端口，
    # 由 host 在分块时按宽度/归一化系数拼好，不编进 blob。
    gb.add_input("x", (1, VEC), "float32")
    gb.add_input("scale", (1, VEC), "float32")
    gb.add_input("bias", (1, VEC), "float32")
    gb.set_shape("h", (1, VEC), "float32")
    gb.add_op("Mul", ["x", "scale"], ["h"])
    gb.set_shape("y", (1, VEC), "float32")
    gb.add_op("Add", ["h", "bias"], ["y"])
    gb.add_output("y", (1, VEC), "float32")


# key -> (IR op kind, graph builder, input port shapes, output port shape)
KERNELS = {
    "linear_f32_tile64": ("linear", _linear,
                          {"x": [1, VEC], "w": [K, N], "b": [1, VEC]}, {"y": [1, VEC]}),
    "linear_mtile_f32_m1024": ("linear_mtile", _linear_mtile,
                               {"x": [M_TILE, VEC], "w": [K, N], "b": [M_TILE, VEC]},
                               {"y": [M_TILE, VEC]}),
    "add_f32_vec64": ("add", _binary("Add"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "sub_f32_vec64": ("sub", _binary("Sub"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "mul_f32_vec64": ("mul", _binary("Mul"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "div_f32_vec64": ("div", _binary("Div"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "relu_f32_vec64": ("relu", _unary("Relu"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "silu_f32_vec64": ("silu", _unary("Silu"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "sigmoid_f32_vec64": ("sigmoid", _unary("Sigmoid"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "tanh_f32_vec64": ("tanh", _unary("Tanh"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "exp_f32_vec64": ("exp", _unary("Exp"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "softmax_f32_vec64": ("softmax", _softmax, {"x": [1, VEC]}, {"y": [1, VEC]}),
    "layernorm_f32_vec64": ("layernorm", _layernorm,
                            {"x": [1, VEC], "scale": [VEC], "bias": [VEC]}, {"y": [1, VEC]}),
    "reduce_sum_f32_vec64": ("reduce_sum", _reduce_chunk("ReduceSum"),
                             {"x": [1, VEC]}, {"y": [1, 1]}),
    "reduce_max_f32_vec64": ("reduce_max", _reduce_chunk("ReduceMax"),
                             {"x": [1, VEC]}, {"y": [1, 1]}),
    "affine_f32_vec64": ("affine", _affine,
                         {"x": [1, VEC], "scale": [1, VEC], "bias": [1, VEC]},
                         {"y": [1, VEC]}),
    "reduce_min_f32_vec64": ("reduce_min", _reduce_chunk("ReduceMin"),
                             {"x": [1, VEC]}, {"y": [1, 1]}),
    "reduce_prod_f32_vec64": ("reduce_prod", _reduce_chunk("ReduceProd"),
                              {"x": [1, VEC]}, {"y": [1, 1]}),
    # 基础逐元素一元算子（任意元素数由 host 按 64 宽分块）
    "abs_f32_vec64": ("abs", _unary("Abs"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "neg_f32_vec64": ("neg", _unary("Neg"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "sqrt_f32_vec64": ("sqrt", _unary("Sqrt"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "log_f32_vec64": ("log", _unary("Log"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "erf_f32_vec64": ("erf", _unary("Erf"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "reciprocal_f32_vec64": ("reciprocal", _unary("Reciprocal"),
                             {"x": [1, VEC]}, {"y": [1, VEC]}),
    "ceil_f32_vec64": ("ceil", _unary("Ceil"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "floor_f32_vec64": ("floor", _unary("Floor"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "round_f32_vec64": ("round", _unary("Round"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "softsign_f32_vec64": ("softsign", _unary("Softsign"),
                           {"x": [1, VEC]}, {"y": [1, VEC]}),
    "hardswish_f32_vec64": ("hardswish", _unary("HardSwish"),
                            {"x": [1, VEC]}, {"y": [1, VEC]}),
    "hardsigmoid_f32_vec64": ("hardsigmoid",
                              _unary("HardSigmoid", alpha=1.0 / 6.0, beta=0.5),
                              {"x": [1, VEC]}, {"y": [1, VEC]}),
    "elu_f32_vec64": ("elu", _unary("Elu", alpha=1.0),
                      {"x": [1, VEC]}, {"y": [1, VEC]}),
    "selu_f32_vec64": ("selu",
                       _unary("Selu", alpha=1.6732632423543772, gamma=1.0507009873554805),
                       {"x": [1, VEC]}, {"y": [1, VEC]}),
    "leakyrelu_f32_vec64": ("leakyrelu", _unary("LeakyRelu", alpha=0.01),
                            {"x": [1, VEC]}, {"y": [1, VEC]}),
    # 基础逐元素二元算子
    "max_f32_vec64": ("max", _binary("Max"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "min_f32_vec64": ("min", _binary("Min"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "pow_f32_vec64": ("pow", _binary("Pow"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "mod_f32_vec64": ("mod", _binary("Mod"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
}


# 逐元素一元/二元内核统一用 EVEC=1024 宽（_unary/_binary 构造器），
# 其余归约/归一化/线性仍按各自固定 tile。
_NON_ELEM_KINDS = {"linear", "linear_mtile", "softmax", "layernorm",
                   "reduce_sum", "reduce_max", "reduce_min", "reduce_prod", "affine"}
for _key, (_kind, _fn, _ins, _outs) in list(KERNELS.items()):
    if _kind in _NON_ELEM_KINDS:
        continue
    _new_ins = {n: ([1, EVEC] if s == [1, VEC] else s) for n, s in _ins.items()}
    _new_outs = {n: ([1, EVEC] if s == [1, VEC] else s) for n, s in _outs.items()}
    KERNELS[_key] = (_kind, _fn, _new_ins, _new_outs)


def build_kernel(key: str, spec, backend: NpuBackend, dtype: str = "float32"):
    kind, fn, in_shapes, out_shapes = spec
    gb = GraphBuilder(f"npux_kernel_{key}")
    for name, shape in in_shapes.items():
        gb.add_input(name, tuple(shape), dtype)
    fn(gb)
    g = gb.build()
    t0 = time.perf_counter()
    blob, meta, ports = backend.compile_blob(g, shapes=g.shapes, dtype=dtype)
    return {
        "kind": kind,
        "blob": blob,
        "inputs": in_shapes,
        "outputs": out_shapes,
        "port_in": list(ports[0]),
        "port_out": list(ports[1]),
        "blob_bytes": len(blob),
        "nodes": meta.get("nodes"),
        "compile_seconds": round(time.perf_counter() - t0, 3),
        "meta": meta,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts", "zero_kernels"))
    ap.add_argument("--platform", default=None, help="目标平台（缺省按本机）")
    ap.add_argument("--dtype", default="float32", choices=["float32"])
    ap.add_argument("--only", default=None, help="逗号分隔的 kernel key 子集")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    backend = NpuBackend()
    if args.platform:
        from npux import vcl
        backend._compiler = vcl.Compiler(target=args.platform)

    keys = list(KERNELS) if not args.only else [k.strip() for k in args.only.split(",") if k.strip()]
    manifest = {
        "format": 1,
        "name": "npux-zero-primitive-kernels",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dtype": args.dtype,
        "tile": {"vec": VEC, "k": K, "n": N, "m": M_TILE, "elem_vec": EVEC},
        "target": getattr(getattr(backend.compiler, "target", None), "platform", None),
        "compiler_version": ".".join(str(x) for x in backend.compiler.info.version[:2]),
        "kernels": {},
    }
    t_all = time.perf_counter()
    for key in keys:
        spec = KERNELS[key]
        rec = build_kernel(key, spec, backend, args.dtype)
        fname = f"{key}.blob"
        path = os.path.join(args.out, fname)
        with open(path, "wb") as fp:
            fp.write(rec.pop("blob"))
        rec["file"] = fname
        rec["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        rec["meta"] = {k: v for k, v in rec["meta"].items()
                       if k in ("target", "device_id", "tiles", "dtype")}
        manifest["kernels"][key] = rec
        print(f"[kernel] {key}: {rec['blob_bytes']} B  compile={rec['compile_seconds']}s  "
              f"sha256={rec['sha256'][:12]}")
    manifest["build_seconds"] = round(time.perf_counter() - t_all, 3)
    mpath = os.path.join(args.out, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=False, indent=2)
    print(f"manifest -> {mpath}  ({len(manifest['kernels'])} kernels, "
          f"{manifest['build_seconds']}s)")


if __name__ == "__main__":
    main()