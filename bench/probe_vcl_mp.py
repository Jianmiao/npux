"""VCL 编译能不能并行：线程测过了是 1.19x（基本等于串行），这里试多进程。

Windows 用 spawn，每个任务要把 xml+wbin（几十上百 MB）序列化过去，
所以顺带把"传权重的代价"也量进去——这才是真实的多进程冷启动成本。
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import onnx

from npuforge import gguf_weights as gw, vcl
from npuforge.formats import gguf_fmt
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

TPL_DIR = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"
GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


def _worker(job):
    xml, wbin, ins, outs = job
    t = time.time()
    blob = vcl.Compiler().compile(xml, wbin,
                                  [vcl.TensorSpec(n, "f32", r) for n, r in ins],
                                  [vcl.TensorSpec(n, "f32", r) for n, r in outs])
    return time.time() - t, len(blob)


def build(name, g):
    m = onnx.load(os.path.join(TPL_DIR, name + ".onnx"), load_external_data=False)
    for i in m.graph.initializer:
        nb = int(__import__("numpy").prod(i.dims)) * onnx.helper.tensor_dtype_to_np_dtype(i.data_type).itemsize
        if nb >= 64 * 1024:
            i.raw_data = b""
    family = ("full" if name.startswith("dec_full") else "prefix" if name.startswith("dec_prefix")
              else "recur" if name.startswith("recur_step") else "suffix")
    slots = {"prefix": gw.LINEAR_PREFIX, "recur": gw.LINEAR_RECUR, "full": gw.FULL}.get(family) \
        or gw.suffix_slots(m)
    by = {i.name: i for i in m.graph.initializer}
    for nm, key in slots.items():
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
    gr = OnnxFrontend().load_proto(m, name)
    xml, wbin = export_ir(gr, weight_dtype="float32")
    ins = [(t.name, len(t.shape)) for t in gr.inputs]
    outs = [(t.name, len(t.shape)) for t in gr.outputs]
    return (xml, wbin, ins, outs), len(wbin)


def main():
    g = gguf_fmt.GGUFFile(GGUF)
    jobs = []
    for name in ("dec_prefix_L0", "dec_suffix_L0"):
        job, nb = build(name, g)
        jobs.append(job)
        print(f"{name} IR 就绪，权重 {nb/2**20:.1f} MB", flush=True)
    g.close()

    t0 = time.time()
    for j in jobs * 2:
        _worker(j)
    serial = time.time() - t0
    print(f"串行 4 张 {serial:.1f}s  ({serial/4:.2f}s/张)", flush=True)

    for w in (2, 4):
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=w) as ex:
            res = list(ex.map(_worker, jobs * 2))
        par = time.time() - t0
        print(f"多进程 {w} 路 编 4 张 {par:.1f}s  加速 {serial/par:.2f}x  "
              f"(单张编译 {sum(r[0] for r in res)/len(res):.2f}s)", flush=True)


if __name__ == "__main__":
    main()