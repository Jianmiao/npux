"""端到端验收：内存路径编出的 blob vs OpenVINO 编出的模型，喂同一份输入比 cos。

这一步过了，就说明"骨架 + GGUF → 内存 IR → 自研 VCL → blob"这条零落盘链路不仅编得动，
数值也是对的；OpenVINO 从此刻起只当尺子。
"""
import time

import numpy as np
import onnx
import openvino as ov

from npuforge import gguf_weights as gw, vcl, zero
from npuforge.formats import gguf_fmt
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

TPL = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode\dec_prefix_L0.onnx"
REF = r"E:\Intel NPU推理后端自建\gguf_decode\dec_prefix_L0.onnx"
GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


def build_ir():
    m = onnx.load(TPL, load_external_data=False)
    for i in m.graph.initializer:
        nb = int(np.prod(i.dims)) * onnx.helper.tensor_dtype_to_np_dtype(i.data_type).itemsize
        if nb >= 64 * 1024:
            i.raw_data = b""
    g = gguf_fmt.GGUFFile(GGUF)
    by = {i.name: i for i in m.graph.initializer}
    for nm, key in gw.LINEAR_PREFIX.items():
        init = by.get(nm)
        if init is None:
            continue
        arr = gw._hf_layout(g, key, 0)
        if key in gw.MINUS_ONE:
            arr = arr - 1.0
        dt = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        p = onnx.numpy_helper.from_array(gw._fit(arr, init.dims, dt), nm)
        m.graph.initializer.remove(init)
        m.graph.initializer.append(p)
    gr = OnnxFrontend().load_proto(m, "dec_prefix_L0")
    return gr, export_ir(gr, weight_dtype="float32")


def main():
    gr, (xml, wbin) = build_ir()
    ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.inputs)]
    outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.outputs)]
    t0 = time.time()
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    print(f"自研 VCL 编译 {time.time() - t0:.2f}s，blob {len(blob) / 2**20:.1f} MB")

    rt = zero.Runtime()
    ng = rt.load(blob)
    print("runtime load ok")

    feeds = {}
    rng = np.random.default_rng(0)
    for t in gr.inputs:
        if str(t.dtype).startswith("float"):
            feeds[t.name] = rng.standard_normal(t.shape).astype(np.float32)
        else:
            feeds[t.name] = np.zeros(t.shape, dtype=np.int64)

    r_new = ng.run(dict(feeds))

    core = ov.Core()
    cm = core.compile_model(core.read_model(REF), "NPU")
    r_ref = cm({k: v for k, v in feeds.items()})

    a = np.asarray(r_new[0] if isinstance(r_new, (list, tuple)) else list(r_new.values())[0],
                   dtype=np.float32).ravel()
    b = np.asarray(r_ref[0], dtype=np.float32).ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"输出维度 {a.size}，cos(自研, OV) = {cos:.6f}，max|diff| = {np.abs(a - b).max():.5f}")


if __name__ == "__main__":
    main()