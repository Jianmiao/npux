"""NPU 到底吃不吃 4bit 权重：同一个 MatMul，int8 与 int4 两版对拍。

关心三件事：
1. 编译能不能过（OV 的 NPU 插件是否接受 INT4 的 DequantizeLinear）；
2. 编译日志里 DQ 落到哪一端（DPU / SHAVE），有没有偷偷 Convert 回 f16；
3. blob 体积和实测延迟，跟 int8、f16 比。

    python bench/probe_int4_npu.py [--m 1] [--k 2560] [--n 4096] [--iters 200]
"""
import argparse
import os
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _pack_int4(vals):
    """int4 打包：每字节两个值，低位在前；最后一维按顺序两两成对。"""
    flat = np.asarray(vals, np.int8).reshape(-1)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, np.int8)])
    lo = (flat[0::2] & 0xF).astype(np.uint8)
    hi = (flat[1::2] & 0xF).astype(np.uint8)
    return (lo | (hi << 4)).tobytes()


def build(m, k, n, bits, seed=0):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((k, n)) * 0.02).astype(np.float32)
    amax = np.abs(w).max(axis=0)
    qmax = 127.0 if bits == 8 else 7.0
    scale = np.maximum(amax / qmax, 1e-8).astype(np.float16)
    q = np.clip(np.round(w / scale.astype(np.float32)[None, :]), -qmax, qmax)

    inits = []
    if bits == 8:
        inits.append(numpy_helper.from_array(q.astype(np.int8), "w_q"))
    else:
        tp = TensorProto()
        tp.name = "w_q"
        tp.data_type = TensorProto.INT4
        tp.dims.extend([k, n])
        tp.raw_data = _pack_int4(q.astype(np.int8))
        inits.append(tp)
    inits.append(numpy_helper.from_array(scale, "w_scale"))

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [m, k])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [m, n])
    nodes = [
        helper.make_node("DequantizeLinear", ["w_q", "w_scale"], ["w_dq"], axis=1),
        helper.make_node("Cast", ["w_dq"], ["w_f16"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["x", "w_f16"], ["y"]),
    ]
    g = helper.make_graph(nodes, f"mm_int{bits}", [x], [y], inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


def bench(cm, m, k, n, iters):
    x = np.random.default_rng(1).standard_normal((m, k)).astype(np.float16)
    feed = {cm.inputs[0].get_any_name(): x}
    for _ in range(10):
        cm(feed)
    t0 = time.perf_counter()
    for _ in range(iters):
        cm(feed)
    return (time.perf_counter() - t0) / iters * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--k", type=int, default=2560)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "artifacts"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    import openvino as ov

    core = ov.Core()
    rows = []
    for bits in (8, 4):
        path = os.path.join(a.out, f"probe_mm_int{bits}.onnx")
        model = build(a.m, a.k, a.n, bits)
        onnx.save(model, path)
        size = os.path.getsize(path)
        ck = {"bits": bits, "onnx_MB": size / 2**20}
        t0 = time.perf_counter()
        try:
            m = core.read_model(path)
            cm = core.compile_model(m, "NPU", {"LOG_LEVEL": "LOG_DEBUG"})
            ck["compile_s"] = time.perf_counter() - t0
            blob = cm.export_model()
            blob = blob.getvalue() if hasattr(blob, "getvalue") else bytes(blob)
            ck["blob_MB"] = len(blob) / 2**20
            ck["ms"] = bench(cm, a.m, a.k, a.n, a.iters)
            ck["ok"] = True
        except Exception as e:
            ck["ok"] = False
            ck["err"] = f"{type(e).__name__}: {str(e)[:300]}"
        rows.append(ck)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in ck.items()},
              flush=True)

    print("\n同形状（m=%d k=%d n=%d）对比：" % (a.m, a.k, a.n))
    for r in rows:
        if r["ok"]:
            print(f"  int{r['bits']}: onnx {r['onnx_MB']:.1f} MB  blob {r['blob_MB']:.1f} MB  "
                  f"编译 {r['compile_s']:.1f}s  {r['ms']:.3f} ms")
        else:
            print(f"  int{r['bits']}: 失败 {r['err']}")


if __name__ == "__main__":
    main()