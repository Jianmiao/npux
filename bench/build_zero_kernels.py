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


def _linear(gb):
    gb.add_input("x", (1, VEC), "float32")
    gb.add_input("w", (K, N), "float32")
    gb.add_input("b", (1, VEC), "float32")
    gb.set_shape("h", (1, VEC), "float32")
    gb.add_op("MatMul", ["x", "w"], ["h"])
    gb.set_shape("y", (1, VEC), "float32")
    gb.add_op("Add", ["h", "b"], ["y"])
    gb.add_output("y", (1, VEC), "float32")


def _binary(op):
    def build(gb):
        gb.add_input("a", (1, VEC), "float32")
        gb.add_input("b", (1, VEC), "float32")
        gb.set_shape("y", (1, VEC), "float32")
        gb.add_op(op, ["a", "b"], ["y"])
        gb.add_output("y", (1, VEC), "float32")
    return build


def _unary(op):
    def build(gb):
        gb.add_input("x", (1, VEC), "float32")
        gb.set_shape("y", (1, VEC), "float32")
        gb.add_op(op, ["x"], ["y"])
        gb.add_output("y", (1, VEC), "float32")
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


# key -> (IR op kind, graph builder, input port shapes, output port shape)
KERNELS = {
    "linear_f32_tile64": ("linear", _linear,
                          {"x": [1, VEC], "w": [K, N], "b": [1, VEC]}, {"y": [1, VEC]}),
    "add_f32_vec64": ("add", _binary("Add"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "sub_f32_vec64": ("sub", _binary("Sub"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "mul_f32_vec64": ("mul", _binary("Mul"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "relu_f32_vec64": ("relu", _unary("Relu"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "silu_f32_vec64": ("silu", _unary("Silu"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "sigmoid_f32_vec64": ("sigmoid", _unary("Sigmoid"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "tanh_f32_vec64": ("tanh", _unary("Tanh"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "softmax_f32_vec64": ("softmax", _softmax, {"x": [1, VEC]}, {"y": [1, VEC]}),
    "layernorm_f32_vec64": ("layernorm", _layernorm,
                            {"x": [1, VEC], "scale": [VEC], "bias": [VEC]}, {"y": [1, VEC]}),
}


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
        "tile": {"vec": VEC, "k": K, "n": N},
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