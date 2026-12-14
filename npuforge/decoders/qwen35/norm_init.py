"""recur_step 图里的 norm_w 需要按层从源图取，构造时回填。"""
import numpy as np
import onnx
from onnx import numpy_helper


def norm_weight_from_recur(path):
    """从 split_L{li}_seq{S}/recur.onnx 里捞出该层的 gated RMSNorm 权重。"""
    m = onnx.load(path)
    for t in m.graph.initializer:
        if "linear_attn.norm.weight" in t.name:
            return numpy_helper.to_array(t).astype(np.float32)
    raise KeyError(f"{path} 里没有 linear_attn.norm.weight")


def set_norm_weight(step_path, w):
    """把 [128] 权重广播成 [1,32,128] 写进 recur_step 图的 norm_w。"""
    m = onnx.load(step_path)
    for t in m.graph.initializer:
        if t.name == "norm_w":
            t.CopyFrom(numpy_helper.from_array(
                np.broadcast_to(w.reshape(1, 1, -1), (1, 32, 128)).astype(np.float32).copy(), "norm_w"))
            break
    onnx.save(m, step_path)
    return step_path