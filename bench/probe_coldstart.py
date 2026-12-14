"""冷启动墙钟：N 张图 × W 个进程，每个进程自己开 GGUF 建图再编译（不走 IPC 传权重）。

这正是 W9b/W9c 要落地的架构，所以测出来的数就是产品数，不是外推。
用法：python bench\\probe_coldstart.py <workers> <graphs>
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
TPL_DIR = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"


def _job(args):
    name, tpl_dir, gguf_path, dtype = args
    import onnx
    import numpy as np

    from npuforge import gguf_weights as gw, vcl
    from npuforge.formats import gguf_fmt
    from npuforge.frontend.ir_export import export_ir
    from npuforge.frontend.onnx_frontend import OnnxFrontend

    t0 = time.time()
    m = onnx.load(os.path.join(tpl_dir, name + ".onnx"), load_external_data=False)
    for i in m.graph.initializer:
        nb = int(np.prod(i.dims)) * onnx.helper.tensor_dtype_to_np_dtype(i.data_type).itemsize
        if nb >= 64 * 1024:
            i.raw_data = b""

    g = gguf_fmt.GGUFFile(gguf_path)
    family = ("full" if name.startswith("dec_full") else "prefix" if name.startswith("dec_prefix")
              else "recur" if name.startswith("recur_step") else "suffix")
    slots = {"prefix": gw.LINEAR_PREFIX, "recur": gw.LINEAR_RECUR, "full": gw.FULL}.get(family) \
        or gw.suffix_slots(m)
    by = {i.name: i for i in m.graph.initializer}
    layer = int(name.split("_L")[1].split("_")[0])
    for nm, key in slots.items():
        init = by.get(nm)
        if init is None:
            continue
        arr = gw._hf_layout(g, key, layer)
        if key in gw.MINUS_ONE:
            arr = arr - 1.0
        dt = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        p = onnx.numpy_helper.from_array(gw._fit(arr, init.dims, dt), nm)
        m.graph.initializer.remove(init)
        m.graph.initializer.append(p)
    gr = OnnxFrontend().load_proto(m, name)
    xml, wbin = export_ir(gr, weight_dtype=dtype)
    t_build = time.time() - t0

    ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.inputs)]
    outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.outputs)]
    t1 = time.time()
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    g.close()
    return name, t_build, time.time() - t1, len(blob)


def graphs(n, kv="kv8"):
    """按真实执行顺序枚举要编的图：每层 prefix+suffix（线性层）或 full（注意力层），
    外加 recur_step。全部以磁盘上真实存在的模板为准。"""
    have = {f[:-5] for f in os.listdir(TPL_DIR) if f.endswith(".onnx")}
    out = []
    for li in range(32):
        for fam in (f"dec_prefix_L{li}", f"dec_suffix_L{li}", f"recur_step_L{li}",
                    f"dec_full_L{li}_{kv}"):
            if fam in have:
                out.append(fam)
    return out[:n]


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    dtype = sys.argv[3] if len(sys.argv) > 3 else "float32"
    names = graphs(n)
    jobs = [(nm, TPL_DIR, GGUF, dtype) for nm in names]

    t0 = time.time()
    if workers <= 1:
        res = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_job, jobs))
    wall = time.time() - t0

    per = wall / n
    print(f"{workers} 进程 × {n} 张：墙钟 {wall:.1f}s  ({per:.2f}s/张)  "
          f"build {sum(r[1] for r in res)/n:.2f}s  compile {sum(r[2] for r in res)/n:.2f}s  "
          f"blob {sum(r[3] for r in res)/2**20:.0f} MB", flush=True)
    print(f"  推算整模型 81 张：{wall / n * 81 / 60:.2f} 分钟", flush=True)


if __name__ == "__main__":
    main()