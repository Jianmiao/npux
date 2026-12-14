"""构造线性注意力单 token 递推图（decode 用）：state_in + 当前 token → out + state_out。

数学与 torch_recurrent_gated_delta_rule 一致：
    state = state * exp(g)
    kv    = sum_k(state * k)
    delta = (v - kv) * beta
    state = state + k ⊗ delta
    out   = sum_k(state * q)
再做 gated RMSNorm(out, z)（按 head 内 128 维归一化）。

输入：q,k,v [1,H,1,K|V] f32；beta,g [1,H,1] f32；z [1,1,Vdim] f16；state_in [1,H,K,V] f32。
输出：out [1,1,Vdim] f16，state_out [1,H,K,V] f32。
"""
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

H, K, V = 32, 128, 128


def build(path: str, heads: int = H, kd: int = K, vd: int = V):
    vdim = heads * vd
    nodes, inits = [], []

    def C(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def N(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))

    c_axes3 = C("axes3", np.array([3], np.int64))
    c_axes2 = C("axes2", np.array([2], np.int64))
    c_keep = C("keep", np.array(1, np.int64))
    c_shp_k = C("shp_k", np.array([1, heads, kd, 1], np.int64))
    c_shp_v = C("shp_v", np.array([1, heads, 1, vd], np.int64))
    c_shp_hv = C("shp_hv", np.array([1, heads, vd], np.int64))
    c_shp_flat = C("shp_flat", np.array([1, vdim], np.int64))
    c_eps = C("eps", np.float32(1e-6))
    c_qs = C("q_scale", np.float32(1.0 / np.sqrt(kd)))
    C("norm_w", np.ones((1, heads, vd), np.float32))  # 占位，运行时按层替换

    N("Cast", ["z"], ["z_f"], to=TensorProto.FLOAT)

    N("Unsqueeze", ["g", c_axes3], ["g_e"])                # [1,H,1,1]
    N("Exp", ["g_e"], ["g_exp"])
    N("Mul", ["state_in", "g_exp"], ["state_g"])           # [1,H,K,V]

    N("Reshape", ["k", c_shp_k], ["k_col"])                # [1,H,K,1]
    N("Reshape", ["v", c_shp_v], ["v_row"])                # [1,H,1,V]
    N("Reshape", ["q", c_shp_k], ["q_col"])                # [1,H,K,1]
    N("Unsqueeze", ["beta", c_axes3], ["beta_e"])          # [1,H,1,1]

    N("Mul", ["state_g", "k_col"], ["sk"])
    N("ReduceSum", ["sk", c_axes2], ["kv"], keepdims=1)    # [1,H,1,V]
    N("Sub", ["v_row", "kv"], ["v_kv"])
    N("Mul", ["v_kv", "beta_e"], ["delta"])
    N("Mul", ["k_col", "delta"], ["k_delta"])
    N("Add", ["state_g", "k_delta"], ["state_out"])        # [1,H,K,V]

    N("Mul", ["q_col", c_qs], ["q_col_s"])             # 图内自带 1/sqrt(K) 缩放
    N("Mul", ["state_out", "q_col_s"], ["sq"])
    N("ReduceSum", ["sq", c_axes2], ["attn"], keepdims=1)  # [1,H,1,V]
    N("Reshape", ["attn", c_shp_hv], ["attn_hv"])          # [1,H,V]

    # gated RMSNorm（head 内 128 维）
    N("Mul", ["attn_hv", "attn_hv"], ["sq_norm"])
    N("ReduceMean", ["sq_norm"], ["var"], axes=[-1], keepdims=1)
    N("Add", ["var", c_eps], ["var_eps"])
    N("Sqrt", ["var_eps"], ["rms"])
    N("Div", ["attn_hv", "rms"], ["normed"])
    N("Mul", ["normed", "norm_w"], ["scaled"])

    N("Reshape", ["z_f", c_shp_hv], ["z_hv"])
    N("Sigmoid", ["z_hv"], ["z_sig"])
    N("Mul", ["z_hv", "z_sig"], ["silu"])
    N("Mul", ["scaled", "silu"], ["y_hv"])
    N("Reshape", ["y_hv", c_shp_flat], ["y_f32"])
    N("Cast", ["y_f32"], ["out"], to=TensorProto.FLOAT16)

    graph = helper.make_graph(
        nodes, "recur_step",
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, heads, 1, kd]),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, [1, heads, 1, kd]),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, [1, heads, 1, vd]),
            helper.make_tensor_value_info("beta", TensorProto.FLOAT, [1, heads, 1]),
            helper.make_tensor_value_info("g", TensorProto.FLOAT, [1, heads, 1]),
            helper.make_tensor_value_info("z", TensorProto.FLOAT16, [1, 1, vdim]),
            helper.make_tensor_value_info("state_in", TensorProto.FLOAT, [1, heads, kd, vd]),
        ],
        [
            helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 1, vdim]),
            helper.make_tensor_value_info("state_out", TensorProto.FLOAT, [1, heads, kd, vd]),
        ],
        initializer=inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    onnx.save(m, path)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"bench\artifacts\qwen35_4b\recur_step.onnx")
    a = ap.parse_args()
    print("saved", build(a.out))