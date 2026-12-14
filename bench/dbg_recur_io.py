"""把 recur.onnx 中间节点加成输出，逐步定位 out 与手算的差异。"""
import numpy as np
import onnx
import openvino as ov
from onnx import TensorProto, helper

CORE = ov.Core()
D = r"bench\artifacts\qwen35_4b\split_L0_seq8"
SRC = D + r"\recur.onnx"
DST = r"bench\artifacts\qwen35_4b\_dbg_recur_io.onnx"

WANT = [
    "/layer/linear_attn/ReduceSum_3_output_0",   # step0 attn  [1,32,1,128]
    "/layer/linear_attn/Reshape_14_output_0",    # 归一化输入
    "/layer/linear_attn/norm/Mul_1_output_0",    # 乘过 weight
    "/layer/linear_attn/norm/Mul_3_output_0",    # 乘过 silu(z)
    "/layer/linear_attn/Reshape_16_output_0",    # 该层输出
]

m = onnx.load(SRC)
have = {o for n in m.graph.node for o in n.output}
for w in WANT:
    assert w in have, w
    m.graph.output.append(helper.make_tensor_value_info(w, TensorProto.FLOAT, None))
onnx.save(m, DST)

rng = np.random.default_rng(0)
hidden = (rng.standard_normal((1, 8, 2560)) * 0.5).astype(np.float32)
pcm = CORE.compile_model(CORE.read_model(D + r"\prefix.onnx"), "CPU")
res = pcm({0: hidden})
feed = {pcm.outputs[i].get_any_name(): np.asarray(res[pcm.outputs[i]]) for i in range(6)}

cm = CORE.compile_model(CORE.read_model(DST), "CPU")
rf = {cm.inputs[i]: feed[cm.inputs[i].get_any_name()] for i in range(6)}
out = cm(rf)
names = [o.get_any_name() for o in cm.outputs]
for i, nm in enumerate(names):
    a = np.asarray(out[cm.outputs[i]])
    print(f"{nm:52s} {a.shape} absmax={np.abs(a).max():.6f}")

attn0 = np.asarray(out[cm.outputs[1]]).reshape(32, 128)

q = feed["/layer/linear_attn/Cast_1_output_0"].astype(np.float64)
k = feed["/layer/linear_attn/Cast_2_output_0"].astype(np.float64)
v = feed["/layer/linear_attn/Cast_3_output_0"].astype(np.float64)
beta = feed["/layer/linear_attn/Cast_4_output_0"].astype(np.float64)
g = feed["/layer/linear_attn/Transpose_6_output_0"].astype(np.float64)
z = feed["/layer/linear_attn/in_proj_z/MatMul_output_0"].astype(np.float64)

st = np.zeros((32, 128, 128))
st = st * np.exp(g[0, :, 0])[:, None, None]
kv = np.einsum("hkv,hk->hv", st, k[0, :, 0])
delta = (v[0, :, 0] - kv) * beta[0, :, 0][:, None]
st = st + k[0, :, 0][:, :, None] * delta[:, None, :]
a0 = np.einsum("hkv,hk->hv", st, q[0, :, 0])
print("cos(attn0)", float((a0.ravel() @ attn0.ravel()) / (np.linalg.norm(a0) * np.linalg.norm(attn0))))
print("scale", float(np.linalg.norm(a0) / np.linalg.norm(attn0)))


def cos(x, y):
    x = np.asarray(x, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


print("shape 归一化输入", np.asarray(out[cm.outputs[2]]).shape)
print("cos(a0 归一化后)", cos(a0 / np.sqrt((a0 * a0).mean(-1, keepdims=True) + 1e-6),
                              np.asarray(out[cm.outputs[2]]).reshape(8, 32, 128)[0]))