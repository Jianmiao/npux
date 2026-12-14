"""把已导出 full-attention 层的 mask 常量改成图输入，测 NPU 是否支持可变 mask。"""
import os, sys, time
import numpy as np
import onnx

SRC = r"E:\Intel NPU推理后端自建\bench\artifacts\qwen35_4b\chain_L3_seq8_sim.onnx"
DST = r"E:\Intel NPU推理后端自建\bench\artifacts\qwen35_4b\maskprobe_L3_seq8.onnx"
SEQ = 8

m = onnx.load(SRC)
mask_init = None
for t in m.graph.initializer:
    if list(t.dims) == [1, 1, SEQ, SEQ]:
        mask_init = t
        break
print("mask init", mask_init.name, mask_init.data_type, flush=True)
name = mask_init.name
# 从 initializer 移除，改为输入
m.graph.initializer.remove(mask_init)
m.graph.input.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, [1, 1, SEQ, SEQ]))
onnx.save(m, DST)
print("saved", DST, flush=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import npuforge as nf
h = np.random.default_rng(0).standard_normal((1, SEQ, 2560)).astype(np.float16) * 0.02
mask = np.tril(np.ones((1, 1, SEQ, SEQ), np.float16))
t = time.time()
net = nf.load(DST, device="npu")
print("compile", round(time.time() - t, 1), flush=True)
y = np.asarray(list(net.run({"hidden": h, name: mask}).values())[0])
print("run", y.shape, float(np.linalg.norm(y)), flush=True)
m2 = np.tril(np.ones((1, 1, SEQ, SEQ), np.float16))
m2[:, :, :, 4:] = 0
y2 = np.asarray(list(net.run({"hidden": h, name: m2}).values())[0])
print("mask2 delta", float(np.abs(y2 - y).max()), flush=True)
net.close()
