"""纯 numpy 逐 token 递推，对照 recur.onnx，定位数学口径差异。"""
import argparse
import os

import numpy as np
import onnx
import openvino as ov
from onnx import helper, numpy_helper

CORE = ov.Core()


def compile_onnx(p, dev="CPU"):
    return CORE.compile_model(CORE.read_model(p), dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"bench\artifacts\qwen35_4b\split_L0_seq8")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    hidden = (rng.standard_normal((1, 8, 2560)) * 0.5).astype(np.float32)

    pcm = compile_onnx(os.path.join(a.dir, "prefix.onnx"))
    res = pcm({0: hidden})
    feed = {pcm.outputs[i].get_any_name(): np.asarray(res[pcm.outputs[i]]) for i in range(6)}
    q = feed["/layer/linear_attn/Cast_1_output_0"].astype(np.float64)
    k = feed["/layer/linear_attn/Cast_2_output_0"].astype(np.float64)
    v = feed["/layer/linear_attn/Cast_3_output_0"].astype(np.float64)
    beta = feed["/layer/linear_attn/Cast_4_output_0"].astype(np.float64)
    g = feed["/layer/linear_attn/Transpose_6_output_0"].astype(np.float64)
    z = feed["/layer/linear_attn/in_proj_z/MatMul_output_0"].astype(np.float64)

    m = onnx.load(os.path.join(a.dir, "recur.onnx"))
    W = {}
    for t in m.graph.initializer:
        W[t.name] = numpy_helper.to_array(t)
    wnorm = W["layer.linear_attn.norm.weight"].astype(np.float64)
    # 找 eps / 缩放常量
    for nm in ("/layer/input_layernorm/Constant_4_output_0", "/layer/input_layernorm/Constant_5_output_0",
               "/layer/input_layernorm/Constant_2_output_0"):
        if nm in W:
            print("const", nm, W[nm])

    state = np.zeros((1, 32, 128, 128), np.float64)
    outs = []
    for t in range(8):
        qe, ke, ve = q[:, :, t], k[:, :, t], v[:, :, t]
        ge, be, ze = g[:, :, t], beta[:, :, t], z[:, t].reshape(1, 32, 128)
        state = state * np.exp(ge)[..., None, None]
        kv = np.einsum("bhkv,bhk->bhv", state, ke)
        delta = (ve - kv) * be[..., None]
        state = state + ke[..., :, None] * delta[..., None, :]
        attn = np.einsum("bhkv,bhk->bhv", state, qe)
        var = (attn * attn).mean(-1, keepdims=True)
        normed = attn / np.sqrt(var + 1e-6) * wnorm
        y = normed * (ze * (1.0 / (1.0 + np.exp(-ze))))
        outs.append(y)
    y_np = np.stack(outs, axis=1)  # [1,8,H,V]

    rcm = compile_onnx(os.path.join(a.dir, "recur.onnx"))
    rf = {o: feed[o.get_any_name()] for o in rcm.inputs}
    y_ref = np.asarray(rcm(rf)[rcm.outputs[0]]).reshape(1, 8, 32, 128)

    def cos(x, y):
        x = np.asarray(x, np.float64).ravel()
        y = np.asarray(y, np.float64).ravel()
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    print("numpy vs recur:", cos(y_np, y_ref))
    for t in range(8):
        print(f"  step{t}", cos(y_np[:, t], y_ref[:, t]),
              "scale", float(np.linalg.norm(y_ref[:, t]) / (np.linalg.norm(y_np[:, t]) + 1e-12)))


if __name__ == "__main__":
    main()