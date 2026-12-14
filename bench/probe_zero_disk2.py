"""骨架 + 内存填权重 → 自研前端 → 自研 IR，全程不落盘，并与现有图集导出的 IR 逐字节比对。

比对通过 = 同传路径产出的编译器输入与老路径完全一致，后面直接喂 VCL 出 blob 即可。
（OpenVINO 只当基准，不参与这条链路。）
"""
import hashlib
import os
import time

import numpy as np
import onnx

from npuforge import gguf_weights as gw
from npuforge.formats import gguf_fmt
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

TPL = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode\dec_prefix_L0.onnx"
REF = r"E:\Intel NPU推理后端自建\gguf_decode\dec_prefix_L0.onnx"
GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


def patch_memory(model, g, layer, slots):
    by_name = {i.name: i for i in model.graph.initializer}
    n = 0
    for nm, key in slots.items():
        init = by_name.get(nm)
        if init is None:
            continue
        arr = gw._hf_layout(g, key, layer)
        if key in gw.MINUS_ONE:
            arr = arr - 1.0
        dt = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        proto = onnx.numpy_helper.from_array(gw._fit(arr, init.dims, dt), nm)
        model.graph.initializer.remove(init)
        model.graph.initializer.append(proto)
        n += 1
    return n


def main():
    t0 = time.time()
    tpl = onnx.load(TPL, load_external_data=False)
    stripped = 0
    for i in tpl.graph.initializer:
        nbytes = int(np.prod(i.dims)) * onnx.helper.tensor_dtype_to_np_dtype(i.data_type).itemsize
        if nbytes >= 64 * 1024:          # 只清大权重；小常量（shape/axis/perm）必须留着
            i.raw_data = b""
            stripped += 1
    print(f"骨架 {len(tpl.SerializeToString()) / 1024:.1f} KB（清空 {stripped} 个大张量），"
          f"耗时 {time.time() - t0:.1f}s")

    t1 = time.time()
    g = gguf_fmt.GGUFFile(GGUF)
    print(f"打开 GGUF {time.time() - t1:.1f}s")
    t2 = time.time()
    n = patch_memory(tpl, g, 0, gw.LINEAR_PREFIX)
    print(f"内存注入 {n} 个张量 {time.time() - t2:.1f}s，图 {len(tpl.SerializeToString()) / 2**20:.1f} MB")

    t3 = time.time()
    gr = OnnxFrontend().load_proto(tpl, os.path.basename(TPL))
    xml_a, wbin_a = export_ir(gr, weight_dtype="float16")
    print(f"自研 IR（内存）{len(xml_a) / 1024:.0f} KB + {len(wbin_a) / 2**20:.1f} MB，"
          f"耗时 {time.time() - t3:.2f}s")

    gr2 = OnnxFrontend().load(REF)
    xml_b, wbin_b = export_ir(gr2, weight_dtype="float16")
    same = hashlib.sha256(xml_a).hexdigest() == hashlib.sha256(xml_b).hexdigest()
    print(f"老路径 IR {len(xml_b) / 1024:.0f} KB + {len(wbin_b) / 2**20:.1f} MB")
    print(f"IR 结构一致：{same}")
    print(f"权重一致：{hashlib.sha256(wbin_a).hexdigest() == hashlib.sha256(wbin_b).hexdigest()}")


if __name__ == "__main__":
    main()