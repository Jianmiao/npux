"""查内存 IR 为什么过不了 VCL：怀疑导出时部分张量仍按 ONNX 的 f32 声明，
而常量被转成了 f16，于是 OV 校验报混型。这里做一次"全 f16 统一"的对照实验。
"""
import os
import time

import numpy as np
import onnx

from npuforge import gguf_weights as gw, vcl
from npuforge.formats import gguf_fmt
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

TPL = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode\dec_prefix_L0.onnx"
GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


def build(gr):
    ins = [vcl.TensorSpec(i, "f16" if str(t.dtype).startswith("float") else "i32", len(t.shape))
           for i, t in enumerate(gr.inputs)]
    outs = [vcl.TensorSpec(i, "f16" if str(t.dtype).startswith("float") else "i32", len(t.shape))
            for i, t in enumerate(gr.outputs)]
    return ins, outs


def main():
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

    gr = OnnxFrontend().load_proto(m, os.path.basename(TPL))
    print("原始 dtype 分布:",
          {k: list(gr.dtypes.values()).count(k) for k in set(gr.dtypes.values())})

    # 全 f16 统一：所有 float32 的张量声明改成 float16
    n = 0
    for k, v in list(gr.dtypes.items()):
        if v == "float32":
            gr.dtypes[k] = "float16"
            n += 1
    print(f"改写 {n} 个张量声明为 f16")

    xml, wbin = export_ir(gr, weight_dtype="float16")
    ins, outs = build(gr)
    t0 = time.time()
    try:
        blob = vcl.Compiler().compile(xml, wbin, ins, outs)
        print(f"VCL 编译成功 {time.time() - t0:.1f}s，blob {len(blob) / 2**20:.1f} MB")
    except Exception as e:
        print("VCL 失败:", str(e)[-600:])


if __name__ == "__main__":
    main()