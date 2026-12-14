"""逐 token decode 链路（prefix_dec + 递推图 + suffix_dec）与整段三段切分对拍。"""
import argparse
import os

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
    dec = DEC

    pre_p = build_prefix_dec(os.path.join(src, "prefix.onnx"), os.path.join(dec, f"dec_prefix_L{li}.onnx"))
    suf_p = build_suffix_dec(os.path.join(src, "suffix.onnx"), os.path.join(dec, f"dec_suffix_L{li}.onnx"))
    stp_p = os.path.join(dec, f"dec_step_L{li}.onnx")
    build_step(stp_p)
    w = None
    for t in onnx.load(os.path.join(src, "recur.onnx")).graph.initializer:
        if "linear_attn.norm.weight" in t.name:
            w = numpy_helper.to_array(t).astype(np.float32)
    set_norm_weight(stp_p, w)

    rng = np.random.default_rng(0)
    hidden = (rng.standard_normal((1, seq, 2560)) * 0.5).astype(np.float16)

    # 整段基线
    pcm = comp(os.path.join(src, "prefix.onnx"), a.dev)
    res = pcm({0: hidden})
    feed = {pcm.outputs[i].get_any_name(): np.asarray(res[pcm.outputs[i]]) for i in range(6)}
    rcm = comp(os.path.join(src, "recur.onnx"), a.dev)
    y = np.asarray(rcm({o: feed[o.get_any_name()] for o in rcm.inputs})[rcm.outputs[0]])
    scm = comp(os.path.join(src, "suffix.onnx"), a.dev)
    sfeed = {scm.inputs[0]: hidden, scm.inputs[1]: y}
    out_seq = np.asarray(scm(sfeed)[scm.outputs[0]])
    print("seq baseline out", out_seq.shape, "absmax", float(np.abs(out_seq).max()))

    # 逐 token
    pdec = comp(pre_p, a.dev)
    step = comp(stp_p, a.dev)
    sdec = comp(suf_p, a.dev)
    cs = np.zeros((1, 8192, 3), np.float16)
    state = np.zeros((1, 32, 128, 128), np.float32)
    outs = []
    for t in range(seq):
        res = pdec({pdec.inputs[0]: hidden[:, t : t + 1], pdec.inputs[1]: cs})
        got = {pdec.outputs[i].get_any_name(): np.asarray(res[pdec.outputs[i]]) for i in range(7)}
        cs = got["conv_state_new"]
        so = step({
            "q": got[O_Q], "k": got[O_K], "v": got[O_V],
            "beta": got[O_B], "g": got[O_G], "z": got[O_Z], "state_in": state,
        })
        y_t = np.asarray(so[step.outputs[0]]).reshape(1, 1, 4096)
        state = np.asarray(so[step.outputs[1]])
        o = sdec({sdec.inputs[0]: hidden[:, t : t + 1], sdec.inputs[1]: y_t})
        outs.append(np.asarray(o[sdec.outputs[0]]))
    out_dec = np.concatenate(outs, axis=1)
    print("decode out", out_dec.shape)
    print("COS_LAYER_OUT", cos(out_dec, out_seq))
    for t in range(seq):
        print(f"  t={t} cos={cos(out_dec[:, t], out_seq[:, t]):.6f} "
              f"maxdiff={float(np.abs(out_dec[:, t].astype(np.float32) - out_seq[:, t].astype(np.float32)).max()):.6f}")


if __name__ == "__main__":
    main()