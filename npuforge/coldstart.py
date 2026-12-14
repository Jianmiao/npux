"""冷启动并行编译：把 decode 的 80 张图摊给多个进程同时编，产物只留在内存。

为什么需要它：
  * 单张图 4.2 s，80 张串行 5.6 分钟——用户明确说不可接受；
  * VCL 的 compile 是 GIL 独占的（线程 4 路只有 1.19×），必须多进程；
  * 但多进程不能靠 IPC 传权重，否则光序列化就吃掉收益。

所以每个进程自己干全套：
    mmap GGUF → 注入该层权重 → 自研前端 → IR → VCL 编 blob
进程之间只回传 blob 本身（一张几十 MB），不传权重组装过程。

实测（18 逻辑核 / 32 GB）：
    串行        4.16 s/张 → 80 张 5.6 min
    8 进程      1.46 s/张 → 80 张 1.97 min   ← 拐点
    14 进程     1.75 s/张 → 2.36 min（带宽饱和，反而变慢）
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

LINEAR = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30]
FULL = [3, 7, 11, 15, 19, 23, 27, 31]

DEFAULT_WORKERS = 8

# 每个进程只初始化一次的东西
_P = {}


def graphs_of(li, kv=32):
    """某层要编的图。线性层三张，注意力层一张。"""
    if li in LINEAR:
        return [f"dec_prefix_L{li}", f"recur_step_L{li}", f"dec_suffix_L{li}"]
    return [f"dec_full_L{li}_kv{kv}"]


def all_graphs(kv=32, layers=None):
    li = LINEAR + FULL if layers in (None, "all") else [int(x) for x in layers]
    out = []
    for i in sorted(set(li)):
        out += graphs_of(i, kv)
    return out


# ------------------------------------------------------------------ 子进程侧


def _init(gguf_path, tpl_dir, dtype):
    from npuforge.formats import gguf_fmt

    _P["gguf"] = gguf_fmt.GGUFFile(gguf_path)
    _P["tpl"] = tpl_dir
    _P["dtype"] = dtype
    _P["compiler"] = None


def _compiler():
    if _P.get("compiler") is None:
        from npuforge import vcl

        _P["compiler"] = vcl.Compiler()
    return _P["compiler"]


def _build_one(name):
    """骨架 + GGUF 权重 → 内存 IR → blob。全程不碰磁盘。"""
    import onnx
    import numpy as np

    from npuforge import gguf_weights as gw
    from npuforge.frontend.ir_export import export_ir
    from npuforge.frontend.onnx_frontend import OnnxFrontend

    g = _P["gguf"]
    tpl = os.path.join(_P["tpl"], name + ".onnx")
    layer = int(name.split("_L")[1].split("_")[0])

    m = onnx.load(tpl, load_external_data=False)
    # 只清大权重，小常量（shape/axis/perm）必须留着，否则前端炸
    for i in m.graph.initializer:
        nb = int(np.prod(i.dims)) * onnx.helper.tensor_dtype_to_np_dtype(i.data_type).itemsize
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
        arr = gw._hf_layout(g, key, layer)
        if key in gw.MINUS_ONE:
            arr = arr - 1.0
        dt = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        p = onnx.numpy_helper.from_array(gw._fit(arr, init.dims, dt), nm)
        m.graph.initializer.remove(init)
        m.graph.initializer.append(p)

    gr = OnnxFrontend().load_proto(m, name)
    xml, wbin = export_ir(gr, weight_dtype=_P["dtype"])
    return gr, xml, wbin


def _job(name):
    from npuforge import vcl

    t0 = time.time()
    try:
        gr, xml, wbin = _build_one(name)
        t_build = time.time() - t0
        ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.inputs)]
        outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.outputs)]
        t1 = time.time()
        blob = _compiler().compile(xml, wbin, ins, outs)
        return name, blob, t_build, time.time() - t1, None
    except Exception as exc:  # 单张失败不该拖垮整批
        return name, None, 0.0, 0.0, f"{type(exc).__name__}: {exc}"


# ------------------------------------------------------------------ 主进程侧


def compile_all(gguf_path, tpl_dir, dtype="float32", kv=32, layers=None,
                workers=DEFAULT_WORKERS, progress=True):
    """并行编完 decode 全部图，返回 {名字: blob}。失败项单独返回，不吞。

    返回 (blobs, report)。report 含每项耗时、总墙钟、失败清单。
    """
    names = all_graphs(kv, layers)
    missing = [n for n in names if not os.path.exists(os.path.join(tpl_dir, n + ".onnx"))]
    if missing:
        raise FileNotFoundError(f"少了 {len(missing)} 张模板，例如 {missing[0]}")

    t0 = time.time()
    blobs, fails, per = {}, [], {}
    if workers <= 1:
        _init(gguf_path, tpl_dir, dtype)
        for n in names:
            nm, blob, tb, tc, err = _job(n)
            if err:
                fails.append((nm, err))
            else:
                blobs[nm] = blob
                per[nm] = (tb, tc)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                                 initargs=(gguf_path, tpl_dir, dtype)) as ex:
            futs = {ex.submit(_job, n): n for n in names}
            for k, fu in enumerate(as_completed(futs), 1):
                nm, blob, tb, tc, err = fu.result()
                if err:
                    fails.append((nm, err))
                else:
                    blobs[nm] = blob
                    per[nm] = (tb, tc)
                if progress and (k % 10 == 0 or k == len(names)):
                    el = time.time() - t0
                    eta = el / k * (len(names) - k)
                    print(f"  [{k}/{len(names)}] {el:.0f}s 已用，预计还剩 {eta:.0f}s", flush=True)

    wall = time.time() - t0
    total = sum(len(b) for b in blobs.values())
    report = {
        "wall": wall,
        "per_graph": per,
        "failed": fails,
        "blob_bytes": total,
        "workers": workers,
        "dtype": dtype,
        "graphs": len(names),
    }
    return blobs, report


# ------------------------------------------------------------------ 可直接跑的会话


class Session:
    """一次冷启动的结果：图名 → 已加载的 zero 图。不再需要 ONNX、不再需要 OV。"""

    def __init__(self, nets, report, load_s=0.0):
        self.nets = nets
        self.report = report
        self.load_s = load_s

    def run(self, name, feeds):
        g = self.nets[name]
        return g.run(feeds)

    def names(self):
        return list(self.nets)

    def __len__(self):
        return len(self.nets)

    def __repr__(self):
        r = self.report
        return (f"<Session {len(self.nets)} 图 {r['dtype']} "
                f"编 {r['wall']:.0f}s 载 {self.load_s:.0f}s "
                f"{r['blob_bytes'] / 2**30:.1f} GB>")


def load_session(gguf_path, tpl_dir, kv=32, dtype="float32",
                 workers=DEFAULT_WORKERS, progress=True):
    """冷启动一条龙：并行编译 → 立刻灌进 zero 运行时 → 返回可跑的 Session。

    blob 全程不落盘，编完就把 GGUF 的映射关掉，稳态只剩 blob。
    """
    from . import zero
    from .formats import gguf_fmt

    blobs, rep = compile_all(gguf_path, tpl_dir, dtype=dtype, kv=kv,
                             workers=workers, progress=progress)
    if rep["failed"]:
        detail = "; ".join(f"{n}: {e}" for n, e in rep["failed"][:3])
        raise RuntimeError(f"{len(rep['failed'])} 张图编译失败，例如 {detail}")

    t0 = time.time()
    rt = zero.Runtime()
    nets = {nm: rt.load(b) for nm, b in blobs.items()}
    load_s = time.time() - t0
    del blobs  # 交给运行时持有，不再留第二份
    gguf_fmt.trim_working_set()
    return Session(nets, rep, load_s)