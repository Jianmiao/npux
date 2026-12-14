"""full 层 decode 图对拍：逐 token decode vs 整段（mask 已修正成 -inf 语义）。"""
import argparse
import os

import numpy as np
import onnx
import openvino as ov
from onnx import numpy_helper

from build_full_decode import DEC, OUT, build

NEG = -65504.0


def comp(p, dev="CPU"):
    return ov.Core().compile_model(ov.Core().read_model(p), dev)


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def make_ref(li, seq):
    """把整段图的 0/1 加性偏置换成标准 -inf mask，作为对拍基准。"""
    src = os.path.join(OUT, f"chain_L{li}_seq{seq}_sim.onnx")
    m = onnx.load(src)
    causal = np.tril(np.ones((seq, seq), np.float32))
    fix = np.full((1, 1, seq, seq), NEG, np.float16)
    fix[0, 0][causal.astype(bool)] = 0.0
    for t in m.graph.initializer:
        if t.name == "/layer/self_attn/Constant_103_output_0":
            t.CopyFrom(numpy_helper.from_array(fix, t.name))
    dst = os.path.join(DEC, f"dbg_L{li}_ref_neginf_seq{seq}.onnx")
    onnx.save(m, dst)
    return dst, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--kv", type=int, default=8)
    ap.add_argument("--dev", default="CPU")
    a = ap.parse_args()
    li, seq, kv = a.layer, a.seq, a.kv
    assert kv >= seq

    ref_p, m = make_ref(li, seq)
    init = {t.name: t for t in m.graph.initializer}
    cos_t = numpy_helper.to_array(init["onnx::Mul_537"]).astype(np.float16)   # [1,1,S,64]
    sin_t = numpy_helper.to_array(init["onnx::Mul_538"]).astype(np.float16)

    dec_p = os.path.join(DEC, f"dec_full_L{li}_kv{kv}.onnx")
    build(os.path.join(OUT, f"chain_L{li}_seq{seq}_sim.onnx"), dec_p, kv)

    rng = np.random.default_rng(li)
    hidden = (rng.standard_normal((1, seq, 2560)) * 0.5).astype(np.float16)

    rcm = comp(ref_p, a.dev)
    out_ref = np.asarray(rcm({0: hidden})[rcm.outputs[0]]).astype(np.float32)

    dcm = comp(dec_p, a.dev)
    k_buf = np.zeros((1, 16, kv, 256), np.float16)
    v_buf = np.zeros((1, 16, kv, 256), np.float16)
    outs = []
    for t in range(seq):
        mask = np.full((1, 1, 1, kv), NEG, np.float16)
        mask[0, 0, 0, : t + 1] = 0.0
        idx = np.zeros((16, 3), np.int64)
        idx[:, 1] = np.arange(16)
        idx[:, 2] = t
        r = dcm({
            "hidden": hidden[:, t : t + 1],
            "past_k": k_buf, "past_v": v_buf,
            "cos": cos_t[:, :, t : t + 1], "sin": sin_t[:, :, t : t + 1],
            "mask": mask, "pos_idx": idx,
        })
        outs.append(np.asarray(r[dcm.outputs[0]]).reshape(1, 1, 2560))
        k_buf = np.asarray(r[dcm.outputs[1]])
        v_buf = np.asarray(r[dcm.outputs[2]])
    out_dec = np.concatenate(outs, axis=1).astype(np.float32)

    print("ref", out_ref.shape, "dec", out_dec.shape, "kv", kv)
    print("COS_FULL", cos(out_dec, out_ref))
    for t in range(seq):
        print(f"  t={t} cos={cos(out_dec[:, t], out_ref[:, t]):.6f} "
              f"maxdiff={np.abs(out_dec[:, t] - out_ref[:, t]).max():.4f}")


if __name__ == "__main__":
    main()