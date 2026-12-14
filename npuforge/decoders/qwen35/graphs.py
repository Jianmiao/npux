"""构造逐 token decode 用的 seq1 图：线性层 prefix_dec（带 conv_state）与 suffix_dec。

prefix_dec：hidden[1,1,2560] + conv_state[1,8192,3] → q,k,v,beta,g,z（与整段 prefix 同名输出）+ conv_state_new
suffix_dec：hidden[1,1,2560] + y[1,1,4096] → out[1,1,2560]（整段 suffix 全是逐 token 运算，只改静态形状）

权重全部从该层已导出的 seq8 子图里按节点关系取，不重新读 HF 权重。
"""
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_PKG = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_PKG, "..", "..", ".."))
OUT = os.environ.get("NPUFORGE_SPLIT_ART") or os.path.join(_ROOT, "bench", "artifacts", "qwen35_4b")
DEC = (os.environ.get("DEC_OUT") or os.environ.get("NPUFORGE_GRAPHS")
       or os.path.join(os.path.expanduser("~"), "DoubaoWork", "npuforge_decode"))
HID = 2560
QKV = 8192
ZV = 4096
HEADS = 32
HD = 128

O_Q = "/layer/linear_attn/Cast_1_output_0"
O_K = "/layer/linear_attn/Cast_2_output_0"
O_V = "/layer/linear_attn/Cast_3_output_0"
O_B = "/layer/linear_attn/Cast_4_output_0"
O_G = "/layer/linear_attn/Transpose_6_output_0"
O_Z = "/layer/linear_attn/in_proj_z/MatMul_output_0"
INT64_MAX = 9223372036854775807


def build_prefix_dec(src: str, dst: str):
    m = onnx.load(src)
    g = m.graph
    init = {t.name: t for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}

    def w_of(matmul_out):
        return numpy_helper.to_array(init[prod[matmul_out].input[1]])

    w_qkv = w_of("/layer/linear_attn/in_proj_qkv/MatMul_output_0")
    w_z = w_of("/layer/linear_attn/in_proj_z/MatMul_output_0")
    w_b = w_of("/layer/linear_attn/in_proj_b/MatMul_output_0")
    w_a = w_of("/layer/linear_attn/in_proj_a/MatMul_output_0")
    w_ln = numpy_helper.to_array(init[prod["/layer/input_layernorm/Mul_1_output_0"].input[1]])
    dt_bias = numpy_helper.to_array(init[prod["/layer/linear_attn/Add_output_0"].input[1]])
    neg_a = numpy_helper.to_array(init[prod["/layer/linear_attn/Mul_1_output_0"].input[0]])
    w_conv = numpy_helper.to_array(init["layer.linear_attn.conv1d.conv.weight"])
    ln_eps = float(numpy_helper.to_array(init["/layer/input_layernorm/Constant_4_output_0"]).ravel()[0])
    l2_eps = numpy_helper.to_array(init["/layer/linear_attn/Constant_27_output_0"])
    l2_one = numpy_helper.to_array(init["/layer/linear_attn/Constant_28_output_0"])

    nodes, inits = [], []

    def C(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def N(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))

    C("w_qkv", w_qkv)
    C("w_z", w_z)
    C("w_b", w_b)
    C("w_a", w_a)
    C("w_ln", w_ln)
    C("dt_bias", dt_bias)
    C("neg_a", neg_a)
    C("w_conv", w_conv)
    C("ln_eps", np.float32(ln_eps))
    C("l2_eps", l2_eps)
    C("l2_one", l2_one)
    C("ax_last", np.array([-1], np.int64))
    C("ax2", np.array([2], np.int64))
    C("shp_hd", np.array([0, -1, HD], np.int64))
    C("tile2", np.array([1, 1, 2, 1], np.int64))
    C("sl_0", np.array([0], np.int64))
    C("sl_1", np.array([2048], np.int64))
    C("sl_2", np.array([4096], np.int64))
    C("sl_3", np.array([8192], np.int64))
    C("cs_1", np.array([1], np.int64))
    C("cs_end", np.array([INT64_MAX], np.int64))

    # ---- input layernorm（f32 计算，再转 f16 进 MatMul）----
    N("Cast", ["hidden"], ["h32"], to=TensorProto.FLOAT)
    N("Mul", ["h32", "h32"], ["h_sq"])
    N("ReduceMean", ["h_sq"], ["h_var"], axes=[-1], keepdims=1)
    N("Add", ["h_var", "ln_eps"], ["h_var_eps"])
    N("Sqrt", ["h_var_eps"], ["h_rms"])
    N("Div", ["h32", "h_rms"], ["h_norm"])
    N("Mul", ["h_norm", "w_ln"], ["h_scaled"])
    N("Cast", ["h_scaled"], ["h16"], to=TensorProto.FLOAT16)

    # ---- 投影 ----
    N("MatMul", ["h16", "w_qkv"], ["qkv"])          # [1,1,8192] f16
    N("Transpose", ["qkv"], ["qkv_t"], perm=[0, 2, 1])   # [1,8192,1]
    N("MatMul", ["h16", "w_z"], [O_Z])              # [1,1,4096] f16
    N("MatMul", ["h16", "w_b"], ["b_raw"])
    N("MatMul", ["h16", "w_a"], ["a_raw"])

    # ---- 因果卷积（kernel=4，conv_state 3 帧 + 当前帧）----
    N("Concat", ["conv_state", "qkv_t"], ["conv_cat"], axis=2)                  # [1,8192,4]
    N("Unsqueeze", ["conv_cat", "ax2"], ["conv_in"])                           # [1,8192,1,4]
    N("Conv", ["conv_in", "w_conv"], ["conv_4d"], group=QKV, kernel_shape=[1, 4],
      pads=[0, 0, 0, 0], strides=[1, 1])                                       # [1,8192,1,1]
    N("Squeeze", ["conv_4d", "ax2"], ["conv_out"])                             # [1,8192,1]
    N("Sigmoid", ["conv_out"], ["conv_sig"])
    N("Mul", ["conv_out", "conv_sig"], ["conv_silu"])
    N("Transpose", ["conv_silu"], ["conv_bs"], perm=[0, 2, 1])                        # [1,1,8192]

    # ---- 拆 q / k / v ----
    N("Slice", ["conv_bs", "sl_0", "sl_1", "ax_last"], ["q_raw"])
    N("Slice", ["conv_bs", "sl_1", "sl_2", "ax_last"], ["k_raw"])
    N("Slice", ["conv_bs", "sl_2", "sl_3", "ax_last"], ["v_raw"])

    for tag, src_t, out_name in (("q", "q_raw", O_Q), ("k", "k_raw", O_K)):
        N("Reshape", [src_t, "shp_hd"], [f"{tag}_h"])           # [1,16,128]
        N("Unsqueeze", [f"{tag}_h", "ax2"], [f"{tag}_hu"])      # [1,16,1,128]
        N("Tile", [f"{tag}_hu", "tile2"], [f"{tag}_h2"])        # [1,16,2,128]
        N("Reshape", [f"{tag}_h2", "shp_hd"], [f"{tag}_hd"])    # [1,32,128]
        N("Mul", [f"{tag}_hd", f"{tag}_hd"], [f"{tag}_sq"])
        N("ReduceSum", [f"{tag}_sq", "ax_last"], [f"{tag}_ss"], keepdims=1)
        N("Add", [f"{tag}_ss", "l2_eps"], [f"{tag}_ss_eps"])
        N("Sqrt", [f"{tag}_ss_eps"], [f"{tag}_rms"])
        N("Div", ["l2_one", f"{tag}_rms"], [f"{tag}_inv"])
        N("Mul", [f"{tag}_hd", f"{tag}_inv"], [f"{tag}_n"])
        N("Unsqueeze", [f"{tag}_n", "ax2"], [f"{tag}_nh"])     # [1,32,1,128]
        N("Cast", [f"{tag}_nh"], [out_name], to=TensorProto.FLOAT)

    N("Reshape", ["v_raw", "shp_hd"], ["v_hd"])
    N("Unsqueeze", ["v_hd", "ax2"], [O_V + "_h"])
    N("Cast", [O_V + "_h"], [O_V], to=TensorProto.FLOAT)

    # ---- beta / g ----
    N("Sigmoid", ["b_raw"], ["b_sig"])
    N("Transpose", ["b_sig"], [O_B + "_h"], perm=[0, 2, 1])      # [1,32,1]
    N("Cast", [O_B + "_h"], [O_B], to=TensorProto.FLOAT)

    N("Cast", ["a_raw"], ["a32"], to=TensorProto.FLOAT)
    N("Add", ["a32", "dt_bias"], ["a_dt"])
    N("Softplus", ["a_dt"], ["a_sp"])
    N("Mul", ["neg_a", "a_sp"], ["g_raw"])
    N("Transpose", ["g_raw"], [O_G + "_h"], perm=[0, 2, 1])
    N("Cast", [O_G + "_h"], [O_G], to=TensorProto.FLOAT)

    # ---- 新 conv_state：[第 2、3 帧, 当前未卷积的 qkv] ----
    N("Slice", ["conv_state", "cs_1", "cs_end", "ax2"], ["cs_drop"])   # [1,8192,2]
    N("Concat", ["cs_drop", "qkv_t"], ["conv_state_new"], axis=2)      # [1,8192,3]

    graph = helper.make_graph(
        nodes, "prefix_dec",
        [
            helper.make_tensor_value_info("hidden", TensorProto.FLOAT16, [1, 1, HID]),
            helper.make_tensor_value_info("conv_state", TensorProto.FLOAT16, [1, QKV, 3]),
        ],
        [
            helper.make_tensor_value_info(O_Q, TensorProto.FLOAT, [1, HEADS, 1, HD]),
            helper.make_tensor_value_info(O_K, TensorProto.FLOAT, [1, HEADS, 1, HD]),
            helper.make_tensor_value_info(O_V, TensorProto.FLOAT, [1, HEADS, 1, HD]),
            helper.make_tensor_value_info(O_B, TensorProto.FLOAT, [1, HEADS, 1]),
            helper.make_tensor_value_info(O_G, TensorProto.FLOAT, [1, HEADS, 1]),
            helper.make_tensor_value_info(O_Z, TensorProto.FLOAT16, [1, 1, ZV]),
            helper.make_tensor_value_info("conv_state_new", TensorProto.FLOAT16, [1, QKV, 3]),
        ],
        initializer=inits,
    )
    mm = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    mm.ir_version = 9
    onnx.checker.check_model(mm)
    onnx.save(mm, dst)
    return dst


def build_suffix_dec(src: str, dst: str):
    m = onnx.load(src)
    for coll in (m.graph.input, m.graph.output, m.graph.value_info):
        for vi in coll:
            dims = vi.type.tensor_type.shape.dim
            if len(dims) == 3:
                dims[1].dim_value = 1
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0")
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--outdir", default=DEC)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for li in [int(x) for x in a.layers.split(",")]:
        src = os.path.join(OUT, f"split_L{li}_seq{a.seq}")
        p = build_prefix_dec(os.path.join(src, "prefix.onnx"), os.path.join(a.outdir, f"dec_prefix_L{li}.onnx"))
        s = build_suffix_dec(os.path.join(src, "suffix.onnx"), os.path.join(a.outdir, f"dec_suffix_L{li}.onnx"))
        print("built", p, s)


if __name__ == "__main__":
    main()