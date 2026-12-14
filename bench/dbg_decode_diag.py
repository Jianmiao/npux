"""逐段定位 decode 与整段执行的差异：prefix_dec / 递推 / suffix_dec 分别对拍。"""
import argparse
import os
import time

import numpy as np
import onnx
import openvino as ov
from onnx import numpy_helper

from build_decode_graphs import DEC, O_B, O_G, O_K, O_Q, O_V, O_Z, build_prefix_dec, build_suffix_dec
from build_recur_step import build as build_step
from dbg_recur_step import set_norm_weight

OUT = r"bench\artifacts\qwen35_4b"
CORE = ov.Core()
SEQ_OUT = [O_Q, O_K, O_V, O_B, O_G, O_Z]


def comp(p, dev="CPU"):
    return CORE.compile_model(CORE.read_model(p), dev)


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--dev", default="CPU")
    a = ap.parse_args()
    li, seq = a.layer, a.seq
    src = os.path.join(OUT, f"split_L{li}_seq{seq}")

    pre_p = build_prefix_dec(os.path.join(src, "prefix.onnx"), os.path.join(DEC, f"dec_prefix_L{li}.onnx"))
    suf_p = build_suffix_dec(os.path.join(src, "suffix.onnx"), os.path.join(DEC, f"dec_suffix_L{li}.onnx"))
    stp_p = os.path.join(DEC, f"dec_step_L{li}.onnx")
    build_step(stp_p)
    for t in onnx.load(os.path.join(src, "recur.onnx")).graph.initializer:
        if "linear_attn.norm.weight" in t.name:
            set_norm_weight(stp_p, numpy_helper.to_array(t).astype(np.float32))

    rng = np.random.default_rng(0)
    hidden = (rng.standard_normal((1, seq, 2560)) * 0.5).astype(np.float16)

    pcm = comp(os.path.join(src, "prefix.onnx"), a.dev)
    res = pcm({0: hidden})
    feed = {pcm.outputs[i].get_any_name(): np.asarray(res[pcm.outputs[i]]) for i in range(6)}
    rcm = comp(os.path.join(src, "recur.onnx"), a.dev)
    y_ref = np.asarray(rcm({o: feed[o.get_any_name()] for o in rcm.inputs})[rcm.outputs[0]]).reshape(1, seq, 4096)
    scm = comp(os.path.join(src, "suffix.onnx"), a.dev)
    out_ref = np.asarray(scm({scm.inputs[0]: hidden, scm.inputs[1]: y_ref})[scm.outputs[0]])

    pdec = comp(pre_p, a.dev)
    step = comp(stp_p, a.dev)
    sdec = comp(suf_p, a.dev)

    cs = np.zeros((1, 8192, 3), np.float16)
    state = np.zeros((1, 32, 128, 128), np.float32)
    ys, outs, pcos = [], [], {k: [] for k in SEQ_OUT}
    for t in range(seq):
        r = pdec({pdec.inputs[0]: hidden[:, t : t + 1], pdec.inputs[1]: cs})
        got = {pdec.outputs[i].get_any_name(): np.asarray(r[pdec.outputs[i]]) for i in range(7)}
        cs = got["conv_state_new"]
        for k in SEQ_OUT:
            f = feed[k]
            ref = f[:, :, t : t + 1] if (f.ndim == 4 or f.shape[1] == 32) else f[:, t : t + 1]
            pcos[k].append(cos(got[k], ref))
        so = step({"q": got[O_Q], "k": got[O_K], "v": got[O_V], "beta": got[O_B],
                   "g": got[O_G], "z": got[O_Z], "state_in": state})
        ys.append(np.asarray(so[step.outputs[0]]).reshape(1, 1, 4096))
        state = np.asarray(so[step.outputs[1]])
        o = sdec({sdec.inputs[0]: hidden[:, t : t + 1], sdec.inputs[1]: ys[-1]})
        outs.append(np.asarray(o[sdec.outputs[0]]).reshape(1, 1, 2560))

    y_dec = np.concatenate(ys, axis=1)
    out_dec = np.concatenate(outs, axis=1)
    print("prefix 各输出逐 token cos:")
    for k in SEQ_OUT:
        print(f"  {k.split('/')[-1]:28s} min={min(pcos[k]):.6f} last={pcos[k][-1]:.6f}")
    print("y  cos", cos(y_dec, y_ref))
    print("out cos", cos(out_dec, out_ref))
    for t in range(seq):
        print(f"  t={t} y={cos(y_dec[:, t], y_ref[:, t]):.6f} out={cos(out_dec[:, t], out_ref[:, t]):.6f}")

    # ---- 单层逐 token 耗时（CPU，warm）----
    n_iter = 20
    for _ in range(3):
        r = pdec({pdec.inputs[0]: hidden[:, 0:1], pdec.inputs[1]: cs})
        g0 = {pdec.outputs[i].get_any_name(): np.asarray(r[pdec.outputs[i]]) for i in range(7)}
        s0 = step({"q": g0[O_Q], "k": g0[O_K], "v": g0[O_V], "beta": g0[O_B],
                   "g": g0[O_G], "z": g0[O_Z], "state_in": state})
        sdec({sdec.inputs[0]: hidden[:, 0:1], sdec.inputs[1]: np.asarray(s0[step.outputs[0]]).reshape(1, 1, 4096)})
    t0 = time.time()
    for _ in range(n_iter):
        r = pdec({pdec.inputs[0]: hidden[:, 0:1], pdec.inputs[1]: cs})
        g0 = {pdec.outputs[i].get_any_name(): np.asarray(r[pdec.outputs[i]]) for i in range(7)}
        s0 = step({"q": g0[O_Q], "k": g0[O_K], "v": g0[O_V], "beta": g0[O_B],
                   "g": g0[O_G], "z": g0[O_Z], "state_in": state})
        sdec({sdec.inputs[0]: hidden[:, 0:1], sdec.inputs[1]: np.asarray(s0[step.outputs[0]]).reshape(1, 1, 4096)})
    dt = (time.time() - t0) / n_iter
    print(f"单层 decode 步耗时（CPU）= {dt*1000:.1f} ms  ×32 层 ≈ {dt*32*1000:.0f} ms/token")



if __name__ == "__main__":
    main()