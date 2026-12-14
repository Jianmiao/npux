"""量清楚"编译一次"到底要多久：把单层流水线拆成四段分别计时。

  骨架读盘 → 从 GGUF 注入权重（含 k-quant 反量化）→ 前端 → IR 导出 → VCL 编 blob

再按 81 张图推算整模型冷启动，并测 VCL 本身能不能并行。
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx

from npuforge import gguf_weights as gw, vcl
from npuforge.formats import gguf_fmt
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

TPL_DIR = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"
GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"

CASES = ["dec_prefix_L0", "dec_suffix_L0"]


def skeleton(name):
    m = onnx.load(os.path.join(TPL_DIR, name + ".onnx"), load_external_data=False)
    for i in m.graph.initializer:
        nb = int(np.prod(i.dims)) * onnx.helper.tensor_dtype_to_np_dtype(i.data_type).itemsize
        if nb >= 64 * 1024:
            i.raw_data = b""
    return m


def build(name, g, dtype="float32"):
    """返回 (graph, xml, wbin, 分段耗时)。"""
    ts = {}
    t = time.time()
    m = skeleton(name)
    ts["骨架"] = time.time() - t

    b = name + ".onnx"
    family = ("full" if b.startswith("dec_full") else "prefix" if b.startswith("dec_prefix")
              else "recur" if b.startswith("recur_step") else "suffix")
    slots = {"prefix": gw.LINEAR_PREFIX, "recur": gw.LINEAR_RECUR, "full": gw.FULL}.get(family) \
        or gw.suffix_slots(m)

    t = time.time()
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
    ts["注入+反量化"] = time.time() - t

    t = time.time()
    gr = OnnxFrontend().load_proto(m, name)
    ts["前端"] = time.time() - t

    t = time.time()
    xml, wbin = export_ir(gr, weight_dtype=dtype)
    ts["IR导出"] = time.time() - t
    return gr, xml, wbin, ts


def main():
    g = gguf_fmt.GGUFFile(GGUF)
    print(f"GGUF 打开（mmap）1 次，后续共用", flush=True)

    built, timings = [], []
    for name in CASES:
        gr, xml, wbin, ts = build(name, g)
        built.append((name, gr, xml, wbin))
        timings.append((name, ts, len(wbin)))
        print(f"{name}: " + "  ".join(f"{k} {v:.2f}s" for k, v in ts.items())
              + f"  | 权重 {len(wbin)/2**20:.1f} MB", flush=True)

    def compile_one(item):
        name, gr, xml, wbin = item
        ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.inputs)]
        outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.outputs)]
        t = time.time()
        blob = vcl.Compiler().compile(xml, wbin, ins, outs)
        return name, time.time() - t, len(blob)

    # 串行 2 张 × 2 轮
    for r in range(2):
        t0 = time.time()
        for it in built:
            nm, dt, nb = compile_one(it)
        print(f"串行 2 张 第{r+1}轮 {time.time()-t0:.2f}s", flush=True)

    for w in (2, 4):
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=w) as ex:
            res = list(ex.map(compile_one, built * (4 // len(built))))
        print(f"VCL 并行 {w} 路 编 4 张 {time.time()-t0:.2f}s", flush=True)

    total_ir = np.mean([s["骨架"] + s["注入+反量化"] + s["前端"] + s["IR导出"] for _, s, _ in timings])
    print(f"\n单层端到端（不含编译）平均 {total_ir:.2f}s；81 张图串行 ≈ {81*total_ir/60:.1f} 分钟", flush=True)
    g.close()


if __name__ == "__main__":
    main()