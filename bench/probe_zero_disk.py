"""验证同传式加载的最后一块拼图：骨架 + GGUF 现填权重，能否全程在内存里
直接 convert → compile，一个字节都不落盘。

成功 = W9 的零磁盘路径成立；失败则退回"单层临时文件，用完即删"。
"""
import os
import time

import numpy as np
import onnx
import openvino as ov

from npuforge import gguf_weights as gw
from npuforge.formats import gguf_fmt

TPL = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode\dec_prefix_L0.onnx"
GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


def main():
    t0 = time.time()
    m = onnx.load(TPL, load_external_data=False)
    for i in m.graph.initializer:
        i.raw_data = b""                      # 骨架化：只留名字和形状
    skel = len(m.SerializeToString())
    print(f"骨架 {skel / 1024:.1f} KB（原 {os.path.getsize(TPL) / 2**20:.1f} MB）")

    g = gguf_fmt.GGUFFile(GGUF)
    by_name = {i.name: i for i in m.graph.initializer}
    n = 0
    for nm, key in gw.LINEAR_PREFIX.items():
        init = by_name.get(nm)
        if init is None:
            continue
        arr = gw._hf_layout(g, key, 0)
        dt = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        proto = onnx.numpy_helper.from_array(gw._fit(arr, init.dims, dt), nm)
        m.graph.initializer.remove(init)
        m.graph.initializer.append(proto)
        n += 1
    print(f"内存注入 {n} 个张量，图的字节数 {len(m.SerializeToString()) / 2**20:.1f} MB，"
          f"耗时 {time.time() - t0:.1f}s")

    t1 = time.time()
    try:
        om = ov.convert_model(m)
        print(f"ov.convert_model(ModelProto) 成功，{time.time() - t1:.1f}s")
    except Exception as e:
        print(f"ModelProto 直转失败：{type(e).__name__}: {str(e)[:200]}")
        return

    t2 = time.time()
    core = ov.Core()
    core.compile_model(om, "NPU")
    print(f"NPU 编译成功，{time.time() - t2:.1f}s；全程零落盘")


if __name__ == "__main__":
    main()