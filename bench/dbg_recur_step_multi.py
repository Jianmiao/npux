"""多层验证：线性层单 token 递推图 vs 整段 recur.onnx（COS_OUT / COS_STATE）。"""
import os
import sys

import numpy as np
import onnx
import openvino as ov
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_recur_step import build
from dbg_recur_step import compile_onnx, expose_final_state, set_norm_weight

OUT = r"bench\artifacts\qwen35_4b"
CORE = ov.Core()

NAMES = [
    "/layer/linear_attn/Cast_1_output_0",           # q
    "/layer/linear_attn/Cast_2_output_0",           # k
    "/layer/linear_attn/Cast_3_output_0",           # v
    "/layer/linear_attn/Cast_4_output_0",           # beta
    "/layer/linear_attn/Transpose_6_output_0",      # g
    "/layer/linear_attn/in_proj_z/MatMul_output_0",  # z
]


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def check(li, seq=8, dev="CPU"):
    d = os.path.join(OUT, f"split_L{li}_seq{seq}")
    rng = np.random.default_rng(li)
    hidden = (rng.standard_normal((1, seq, 2560)) * 0.5).astype(np.float32)

    pcm = compile_onnx(os.path.join(d, "prefix.onnx"), dev)
    res = pcm({0: hidden})
    feed = {pcm.outputs[i].get_any_name(): np.asarray(res[pcm.outputs[i]]) for i in range(6)}

    rcm = compile_onnx(os.path.join(d, "recur.onnx"), dev)
    y_ref = np.asarray(rcm({o: feed[o.get_any_name()] for o in rcm.inputs})[rcm.outputs[0]])

    st_src = os.path.join(OUT, f"_dbg_state_L{li}_seq{seq}.onnx")
    expose_final_state(os.path.join(d, "recur.onnx"), st_src)
    scm = compile_onnx(st_src, dev)
    sres = scm({o: feed[o.get_any_name()] for o in scm.inputs})
    state_ref = np.asarray(sres[scm.outputs[-1]])

    stp = os.path.join(OUT, f"recur_step_L{li}.onnx")
    build(stp)
    w = None
    for t in onnx.load(os.path.join(d, "recur.onnx")).graph.initializer:
        if "linear_attn.norm.weight" in t.name:
            w = numpy_helper.to_array(t).astype(np.float32)
    set_norm_weight(stp, w)
    step = compile_onnx(stp, dev)

    state = np.zeros((1, 32, 128, 128), np.float32)
    ys = []
    for t in range(seq):
        o = step({
            "q": feed[NAMES[0]][:, :, t : t + 1],
            "k": feed[NAMES[1]][:, :, t : t + 1],
            "v": feed[NAMES[2]][:, :, t : t + 1],
            "beta": feed[NAMES[3]][:, :, t : t + 1],
            "g": feed[NAMES[4]][:, :, t : t + 1],
            "z": feed[NAMES[5]][:, t : t + 1],
            "state_in": state,
        })
        ys.append(np.asarray(o[step.outputs[0]]).reshape(1, 1, 4096))
        state = np.asarray(o[step.outputs[1]])
    y_step = np.concatenate(ys, axis=1)
    return cos(y_step, y_ref), cos(state, state_ref)


def main():
    layers = [int(x) for x in (sys.argv[1:] or ["0", "1", "6", "30"])]
    for li in layers:
        co, cs = check(li)
        print(f"L{li:02d}  COS_OUT={co:.12f}  COS_STATE={cs:.12f}", flush=True)


if __name__ == "__main__":
    main()