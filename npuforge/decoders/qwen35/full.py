"""构造 full-attention 层的逐 token decode 图（带 past-KV）。

结构取自 chain_L{li}_seq{S}_sim.onnx：
  input_layernorm → q_proj(8192=16×512) → 前 256 做 q_norm+RoPE，后 256 当 sigmoid gate
  k_proj/v_proj(1024=4×256) → k_norm → RoPE；GQA 4→16（每头连续复制 4 次）
  scores = q·kᵀ * 0.0625 + mask，softmax，·v → ⊙gate → o_proj → 残差 → post_ln → MLP → 残差

KV 用固定桶长 buffer（默认 32），按位置 ScatterND 写入，mask 由 host 每步生成（-inf 语义）。
RoPE 的 cos/sin 与置换矩阵都从原图常量取，保证与已导出子图口径一致。
"""
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OUT = r"bench\artifacts\qwen35_4b"
DEC = os.environ.get("DEC_OUT") or r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"

HID = 2560
HEADS = 16
KVH = 4
HD = 256
ROT = 64
QO = HEADS * HD * 2     # 8192
KVD = KVH * HD          # 1024
GATE = HEADS * HD       # 4096
MLP = 9216
INT64_MAX = 9223372036854775807
NEG = -65504.0


def build(src: str, dst: str, kv_len: int = 32):
    m = onnx.load(src)
    g = m.graph
    init = {t.name: t for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}

    def w(matmul_out):
        return numpy_helper.to_array(init[prod[matmul_out].input[1]])

    w_q = w("/layer/self_attn/q_proj/MatMul_output_0")
    w_k = w("/layer/self_attn/k_proj/MatMul_output_0")
    w_v = w("/layer/self_attn/v_proj/MatMul_output_0")
    w_o = w("/layer/self_attn/o_proj/MatMul_output_0")
    w_qn = numpy_helper.to_array(init[prod["/layer/self_attn/q_norm/Mul_1_output_0"].input[1]])
    w_kn = numpy_helper.to_array(init[prod["/layer/self_attn/k_norm/Mul_1_output_0"].input[1]])
    w_ln = numpy_helper.to_array(init[prod["/layer/input_layernorm/Mul_1_output_0"].input[1]])
    w_pln = numpy_helper.to_array(init[prod["/layer/post_attention_layernorm/Mul_1_output_0"].input[1]])
    w_gate = w("/layer/mlp/gate_proj/MatMul_output_0")
    w_up = w("/layer/mlp/up_proj/MatMul_output_0")
    w_down = w("/layer/mlp/down_proj/MatMul_output_0")
    perm = numpy_helper.to_array(init["/layer/self_attn/ScatterND_1_output_0"])
    eps = numpy_helper.to_array(init["/layer/input_layernorm/Constant_1_output_0"])
    scale = numpy_helper.to_array(init["/layer/self_attn/Constant_102_output_0"])

    nodes, inits = [], []

    def C(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def N(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))

    C("w_q", w_q)
    C("w_k", w_k)
    C("w_v", w_v)
    C("w_o", w_o)
    C("w_qn", w_qn)
    C("w_kn", w_kn)
    C("w_ln", w_ln)
    C("w_pln", w_pln)
    C("w_gate", w_gate)
    C("w_up", w_up)
    C("w_down", w_down)
    C("perm", perm)
    C("eps", eps)
    C("scale", scale)
    C("ax_last", np.array([-1], np.int64))
    C("ax2", np.array([2], np.int64))
    C("keep", np.array(1, np.int64))
    C("sl_0", np.array([0], np.int64))
    C("sl_256", np.array([256], np.int64))
    C("sl_512", np.array([512], np.int64))
    C("sl_end", np.array([INT64_MAX], np.int64))
    C("shp_qall", np.array([1, HEADS, 1, 512], np.int64))
    C("shp_hd", np.array([0, -1, HD], np.int64))
    C("shp_gate", np.array([1, 1, GATE], np.int64))
    C("tile4", np.array([1, 1, 4, 1, 1], np.int64))
    C("shp_k16", np.array([1, HEADS, 1, HD], np.int64))
    C("shp_upd", np.array([HEADS, HD], np.int64))
    C("perm_kb", np.array([0, 1, 3, 2], np.int64))
    C("perm_bs", np.array([0, 2, 1, 3], np.int64))
    C("one", np.float32(1.0))

    def ln(x, weight, out):
        """f16 → f32 RMSNorm(*weight f32) → f16"""
        N("Cast", [x], [out + "_f32"], to=TensorProto.FLOAT)
        N("Mul", [out + "_f32", out + "_f32"], [out + "_sq"])
        N("ReduceMean", [out + "_sq"], [out + "_var"], axes=[-1], keepdims=1)
        N("Add", [out + "_var", "eps"], [out + "_vare"])
        N("Sqrt", [out + "_vare"], [out + "_rms"])
        N("Div", [out + "_f32", out + "_rms"], [out + "_n"])
        N("Mul", [out + "_n", weight], [out + "_w"])
        N("Cast", [out + "_w"], [out], to=TensorProto.FLOAT16)

    # ---- attention 前的 layernorm ----
    ln("hidden", "w_ln", "x16")

    # ---- q / gate ----
    N("MatMul", ["x16", "w_q"], ["q_all"])                      # [1,1,8192]
    N("Reshape", ["q_all", "shp_qall"], ["q_4d"])               # [1,16,1,512]
    N("Slice", ["q_4d", "sl_0", "sl_256", "ax_last"], ["q_pre"])
    N("Slice", ["q_4d", "sl_256", "sl_512", "ax_last"], ["q_gate_4d"])
    ln("q_pre", "w_qn", "q_normed")                             # [1,16,1,256]
    N("Reshape", ["q_gate_4d", "shp_gate"], ["q_gate"])         # [1,1,4096]
    N("Sigmoid", ["q_gate"], ["gate_sig"])

    # ---- k / v ----
    N("MatMul", ["x16", "w_k"], ["k_all"])                      # [1,1,1024]
    N("Reshape", ["k_all", "shp_hd"], ["k_hd"])                 # [1,4,256]
    N("Unsqueeze", ["k_hd", "ax2"], ["k_4d"])                   # [1,4,1,256]
    ln("k_4d", "w_kn", "k_normed")

    N("MatMul", ["x16", "w_v"], ["v_all"])
    N("Reshape", ["v_all", "shp_hd"], ["v_hd"])
    N("Unsqueeze", ["v_hd", "ax2"], ["v_4d"])                   # [1,4,1,256]

    # ---- partial RoPE（只转前 64 维）----
    def rope(x, tag):
        N("Slice", [x, "sl_0", "sl_64", "ax_last"], [tag + "_lo"])
        N("Slice", [x, "sl_64", "sl_end", "ax_last"], [tag + "_hi"])
        N("Mul", [tag + "_lo", "cos"], [tag + "_a"])
        N("MatMul", [tag + "_lo", "perm"], [tag + "_rot"])
        N("Mul", [tag + "_rot", "sin"], [tag + "_b"])
        N("Add", [tag + "_a", tag + "_b"], [tag + "_rope"])
        N("Concat", [tag + "_rope", tag + "_hi"], [tag + "_out"], axis=-1)

    C("sl_64", np.array([ROT], np.int64))
    rope("q_normed", "qr")
    rope("k_normed", "kr")

    # ---- GQA 4 → 16（每头连续复制 4 次）----
    for tag, src_t in (("k", "kr_out"), ("v", "v_4d")):
        N("Unsqueeze", [src_t, "ax2"], [tag + "_u"])            # [1,4,1,1,256]
        N("Tile", [tag + "_u", "tile4"], [tag + "_t"])          # [1,4,4,1,256]
        N("Reshape", [tag + "_t", "shp_k16"], [tag + "_16"])    # [1,16,1,256]

    # ---- 写入 KV buffer ----
    N("Reshape", ["k_16", "shp_upd"], ["k_upd"])                # [16,256]
    N("Reshape", ["v_16", "shp_upd"], ["v_upd"])
    N("ScatterND", ["past_k", "pos_idx", "k_upd"], ["k_buf"])
    N("ScatterND", ["past_v", "pos_idx", "v_upd"], ["v_buf"])

    # ---- attention ----
    N("Transpose", ["k_buf"], ["kb"], perm=[0, 1, 3, 2])                # [1,16,Kv,256] → [1,16,256,Kv]
    N("MatMul", ["qr_out", "kb"], ["scores"])                   # [1,16,1,Kv]
    N("Mul", ["scores", "scale"], ["scaled"])
    N("Add", ["scaled", "mask"], ["biased"])
    N("Softmax", ["biased"], ["probs"], axis=-1)
    N("Cast", ["probs"], ["probs32"], to=TensorProto.FLOAT)
    N("Cast", ["probs32"], ["probs16"], to=TensorProto.FLOAT16)
    N("MatMul", ["probs16", "v_buf"], ["ctx"])                  # [1,16,1,256]
    N("Transpose", ["ctx"], ["ctx_bs"], perm=[0, 2, 1, 3])              # [1,1,16,256]
    N("Reshape", ["ctx_bs", "shp_gate"], ["ctx_flat"])          # [1,1,4096]

    N("Mul", ["ctx_flat", "gate_sig"], ["gated"])
    N("MatMul", ["gated", "w_o"], ["o_out"])                    # [1,1,2560]
    N("Add", ["hidden", "o_out"], ["h1"])

    # ---- post-layernorm + MLP ----
    ln("h1", "w_pln", "h2")
    N("MatMul", ["h2", "w_gate"], ["mlp_g"])
    N("Sigmoid", ["mlp_g"], ["mlp_sig"])
    N("Mul", ["mlp_g", "mlp_sig"], ["mlp_act"])
    N("MatMul", ["h2", "w_up"], ["mlp_up"])
    N("Mul", ["mlp_act", "mlp_up"], ["mlp_m"])
    N("MatMul", ["mlp_m", "w_down"], ["mlp_d"])
    N("Add", ["h1", "mlp_d"], ["out"])

    graph = helper.make_graph(
        nodes, "full_dec",
        [
            helper.make_tensor_value_info("hidden", TensorProto.FLOAT16, [1, 1, HID]),
            helper.make_tensor_value_info("past_k", TensorProto.FLOAT16, [1, HEADS, kv_len, HD]),
            helper.make_tensor_value_info("past_v", TensorProto.FLOAT16, [1, HEADS, kv_len, HD]),
            helper.make_tensor_value_info("cos", TensorProto.FLOAT16, [1, 1, 1, ROT]),
            helper.make_tensor_value_info("sin", TensorProto.FLOAT16, [1, 1, 1, ROT]),
            helper.make_tensor_value_info("mask", TensorProto.FLOAT16, [1, 1, 1, kv_len]),
            helper.make_tensor_value_info("pos_idx", TensorProto.INT64, [HEADS, 3]),
        ],
        [
            helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 1, HID]),
            helper.make_tensor_value_info("k_buf", TensorProto.FLOAT16, [1, HEADS, kv_len, HD]),
            helper.make_tensor_value_info("v_buf", TensorProto.FLOAT16, [1, HEADS, kv_len, HD]),
        ],
        initializer=inits,
    )
    mm = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    mm.ir_version = 9
    onnx.checker.check_model(mm)
    os.makedirs(DEC, exist_ok=True) if False else None
    onnx.save(mm, dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3")
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--kv", type=int, default=32)
    ap.add_argument("--outdir", default=DEC)
    a = ap.parse_args()
    for li in [int(x) for x in a.layers.split(",")]:
        src = os.path.join(OUT, f"chain_L{li}_seq{a.seq}_sim.onnx")
        dst = os.path.join(a.outdir, f"dec_full_L{li}_kv{a.kv}.onnx")
        print("built", build(src, dst, a.kv))


if __name__ == "__main__":
    main()
