"""8 个 full 层统一对拍 + 单步耗时（ref 图走内存，不落盘）。"""
import argparse
import os
import time

import numpy as np
import onnx
import openvino as ov
from onnx import numpy_helper

from build_full_decode import DEC, OUT, build

NEG = -65504.0
FULL = [3, 7, 11, 15, 19, 23, 27, 31]


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def ref_model(m):
    """内存里把 mask 常量换成 -inf 语义，返回可 read_model 的字节流。"""
    hit = False
    for t in m.graph.initializer:
        if t.name == "/layer/self_attn/Constant_103_output_0":
            s = list(t.dims)[2]
            causal = np.tril(np.ones((s, s), np.float32))
            fix = np.full((1, 1, s, s), NEG, np.float16)
            fix[0, 0][causal.astype(bool)] = 0.0
            t.CopyFrom(numpy_helper.from_array(fix, t.name))
            hit = True
    if not hit:
        raise KeyError("mask 常量未找到，" + m.graph.name)
    return m.SerializeToString()


def core_compile(data, dev):
    core = ov.Core()
    mdl = core.read_model(model=data, weights=data)
    return core.compile_model(mdl, dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default=",".join(str(x) for x in FULL))
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--kv", type=int, default=8)
    ap.add_argument("--dev", default="NPU")
    ap.add_argument("--time", type=int, default=1)
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]

    dev = a.dev
    try:
        ov.Core().get_property("NPU", "SUPPORTED_PROPERTIES")
    except Exception as e:
        print("NPU 不可用，退 CPU:", str(e)[:80])
        dev = "CPU"

    rows = []
    for li in layers:
        src = os.path.join(OUT, f"chain_L{li}_seq{a.seq}_sim.onnx")
        m = onnx.load(src)
        init = {t.name: t for t in m.graph.initializer}
        cos_t = numpy_helper.to_array(init["onnx::Mul_537"]).astype(np.float16)
        sin_t = numpy_helper.to_array(init["onnx::Mul_538"]).astype(np.float16)

        dec_p = os.path.join(DEC, f"dec_full_L{li}_kv{a.kv}.onnx")
        build(src, dec_p, a.kv)

        dcm = core_compile(open(dec_p, "rb").read(), dev)
        rcm = core_compile(ref_model(m), dev)

        rng = np.random.default_rng(li)
        hidden = (rng.standard_normal((1, a.seq, 2560)) * 0.5).astype(np.float16)
        out_ref = np.asarray(rcm({0: hidden})[rcm.outputs[0]]).astype(np.float32)

        k_buf = np.zeros((1, 16, a.kv, 256), np.float16)
        v_buf = np.zeros((1, 16, a.kv, 256), np.float16)
        outs, per = [], []
        for t in range(a.seq):
            mask = np.full((1, 1, 1, a.kv), NEG, np.float16)
            mask[0, 0, 0, : t + 1] = 0.0
            idx = np.zeros((16, 3), np.int64)
            idx[:, 1] = np.arange(16)
            idx[:, 2] = t
            feed = {"hidden": hidden[:, t : t + 1], "past_k": k_buf, "past_v": v_buf,
                    "cos": cos_t[:, :, t : t + 1], "sin": sin_t[:, :, t : t + 1],
                    "mask": mask, "pos_idx": idx}
            t0 = time.perf_counter()
            r = dcm(feed)
            per.append((time.perf_counter() - t0) * 1000)
            outs.append(np.asarray(r[dcm.outputs[0]]).reshape(1, 1, 2560))
            k_buf, v_buf = np.asarray(r[dcm.outputs[1]]), np.asarray(r[dcm.outputs[2]])
        out_dec = np.concatenate(outs, axis=1).astype(np.float32)

        tc = [cos(out_dec[:, t], out_ref[:, t]) for t in range(a.seq)]
        rows.append((li, cos(out_dec, out_ref), min(tc), max(per[1:] or per)))
        print(f"L{li:02d} COS={rows[-1][1]:.9f} min_tok={min(tc):.9f} "
              f"step_max={rows[-1][3]:.2f}ms", flush=True)

    print("\n=== summary (dev=%s kv=%d seq=%d) ===" % (dev, a.kv, a.seq))
    print("layers ok:", sum(1 for r in rows if r[2] > 0.9999), "/", len(rows))
    print("avg step ms:", round(np.mean([r[3] for r in rows]), 2))


if __name__ == "__main__":
    main()