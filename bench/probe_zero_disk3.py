"""端到端零落盘：骨架 + GGUF → 内存 ONNX → 自研 IR → VCL 直编 blob（不写任何临时文件）。

成功判据：编出 blob、能 load 进 runtime、输出形状正确；且全程除最终 blob 外无写盘。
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
OUT = r"H:\npuforge_w9\dec_prefix_L0.blob"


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

    for wdt, prec in (("float32", "f32"), ("float16", "f16")):
        xml, wbin = export_ir(gr, weight_dtype=wdt)

        ins = [vcl.TensorSpec(i, "f16" if str(t.dtype).startswith("float") else "i32", len(t.shape))
               for i, t in enumerate(gr.inputs)]
        outs = [vcl.TensorSpec(i, "f16" if str(t.dtype).startswith("float") else "i32", len(t.shape))
                for i, t in enumerate(gr.outputs)]

        t0 = time.time()
        try:
            blob = vcl.Compiler().compile(xml, wbin, ins, outs)
        except Exception as e:
            print(f"{wdt}: VCL 失败 {type(e).__name__} {str(e)[:160]}")
            continue
        print(f"{wdt}: VCL 编译 {time.time() - t0:.2f}s，blob {len(blob) / 2**20:.1f} MB")

        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        p = OUT.replace(".blob", f"_{prec}.blob")
        with open(p, "wb") as f:
            f.write(blob)
        print(f"  → {p}")


if __name__ == "__main__":
    main()