"""S7 对拍：自研 OpenCL kernel vs OpenVINO GPU plugin，同一组真实形状。

比的是「同一个算子、同一份数据」的耗时，不是整模型——整模型里还有 layout reorder 和
kernel 融合，混在一起看不出自研 kernel 本身的位置。

OV 侧的基线用单算子图：我们的 IR → export_ir → read_model → compile_model("GPU") → 预热后计时。
"""
import json
import os
import sys
import time

import numpy as np
import openvino as ov

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.cl import CL
from npuforge.cl import kernels as K
from npuforge.frontend.ir_export import export_ir
from npuforge.ir import GraphBuilder

rng = np.random.default_rng(37)
core = ov.Core()
rep = {"device": None, "cases": []}


def ov_single(op_type, in_shapes, weight_shape, inputs, attrs=None, n=20, warm=10):
    """单算子图测 OV GPU（us）。权重走 Constant，不当图输入——否则每次推理都重传权重，
    量到的是上传带宽而不是算力（这一条第一版就踩了：qwen FC 实测 24.8 ms，profile 里只有 0.37 ms）。
    """
    b = GraphBuilder(f"ov_{op_type.lower()}")
    names = []
    for i, shp in enumerate(in_shapes):
        nm = f"x{i}"
        b.add_input(nm, shp, "float32")
        names.append(nm)
    b.add_weight("wt", np.asarray(inputs[-1], np.float32)) if weight_shape else None
    ins = names + (["wt"] if weight_shape else [])
    # 注意 GraphBuilder.add_op 的 attrs 是 **kwargs，不是字典参数：
    # 写成 attrs={...} 会被包成 {"attrs": {...}}，导出器读不到 strides/group，静默退化成默认值。
    b.add_op(op_type, ins, ["y"], **(attrs or {}))
    b.set_shape("y", _out_shape(op_type, in_shapes + ([weight_shape] if weight_shape else []),
                                attrs), "float32")
    b.add_output("y", b.shapes["y"], "float32")
    g = b.build()
    xml, wts = export_ir(g)
    cm = core.compile_model(core.read_model(xml, wts), "GPU")
    ir = cm.create_infer_request()
    feeds = {i: inputs[i] for i in range(len(in_shapes))}
    for _ in range(warm):
        ir.infer(feeds)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        ir.infer(feeds)
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return ts[len(ts) // 2]


def _out_shape(op_type, shapes, attrs):
    if op_type == "MatMul":
        return (shapes[0][0], shapes[1][1])
    if op_type == "Conv":
        x, w = shapes
        s = (attrs or {}).get("strides", [1, 1])[0]
        p = (attrs or {}).get("pads", [0, 0, 0, 0])
        OH = (x[2] + p[0] + p[2] - w[2]) // s + 1
        OW = (x[3] + p[1] + p[3] - w[3]) // s + 1
        return (x[0], w[0], OH, OW)
    if op_type == "Softmax":
        return tuple(shapes[0])
    raise ValueError(op_type)


def add(case):
    rep["cases"].append(case)
    def fmt(v):
        return f"{v:>8.1f}" if isinstance(v, (int, float)) else f"{'—':>8}"
    print(f"  {case['name']:<28} kern={fmt(case.get('kernel_us'))}"
          f" io={fmt(case.get('ours_us'))} ov={fmt(case.get('ov_us'))}"
          f" x{case.get('ratio')}  {case.get('verdict', '')}"
          + (f"  {str(case['error'])[:70]}" if case.get("error") else ""))


cl = CL()
rep["device"] = f"{cl.platform_name} / {cl.device_name}"
print("CL:", rep["device"])

# ---------------- GEMM ----------------
GEMM_CASES = [
    ("bert-fc 128x768x3072", 128, 768, 3072),
    ("qwen-fc 128x896x4864", 128, 896, 4864),
    ("whisper-mm 1500x384x384", 1500, 384, 384),
    ("resnet-fc 1x512x1000", 1, 512, 1000),
    ("big 512x1024x1024", 512, 1024, 1024),
]
gemm_prog = cl.program(K.GEMM_SRC)
for name, M, Nn, Kk in GEMM_CASES:
    A = rng.standard_normal((M, Kk)).astype(np.float32) * 0.1
    B = rng.standard_normal((Kk, Nn)).astype(np.float32) * 0.1
    ref = A @ B
    bbuf = cl.buffer(B)                       # 权重常驻
    cbuf = cl.buffer(nbytes=M * Nn * 4, shape=(M, Nn))
    abuf = cl.buffer(A)
    ah = cl.buffer(A, host_ptr=True)          # 零拷贝：直接别名 host 内存
    out = K.gemm(cl, A, B, gemm_prog, bbuf, cbuf, abuf)
    err = float(np.abs(out - ref).max())
    cos = float((out.ravel() @ ref.ravel()) /
                (np.linalg.norm(out) * np.linalg.norm(ref)))
    ts = []
    for _ in range(30):
        t0 = time.perf_counter()
        K.gemm(cl, A, B, gemm_prog, bbuf, cbuf, ah, do_read=False)
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    kern_us = round(ts[len(ts) // 2], 1)
    ts = []
    for _ in range(20):
        abuf.write(A)
        t0 = time.perf_counter()
        K.gemm(cl, A, B, gemm_prog, bbuf, cbuf, abuf)
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    ours = round(ts[len(ts) // 2], 1)
    try:
        ovt = round(ov_single("MatMul", [(M, Kk)], (Kk, Nn), [A, B]), 1)
    except Exception as e:
        ovt = None
        print("   ov 失败:", type(e).__name__, str(e)[:80])
    ah.release()
    abuf.release()
    bbuf.release()
    cbuf.release()
    add({"name": name, "op": "gemm", "M": M, "N": Nn, "K": Kk,
         "max_abs": err, "cos": round(cos, 9), "kernel_us": kern_us,
         "ours_us": ours, "ov_us": ovt,
         "ratio": round(ovt / kern_us, 3) if ovt else None,
         "ratio_io": round(ovt / ours, 3) if ovt else None,
         "verdict": ("KEEP" if ovt and ovt / kern_us >= 1.0 else "ROLLBACK") if ovt else "NO_BASELINE",
         "gflops": round(2.0 * M * Nn * Kk / (kern_us * 1e-6) / 1e9, 1)})

# ---------------- Conv ----------------
CONV_CASES = [
    ("resnet-conv1 3x224->64 k7s2", (1, 3, 224, 224), (64, 3, 7, 7), 2, 3),
    ("resnet-stage2 64x56->64 k3s1", (1, 64, 56, 56), (64, 64, 3, 3), 1, 1),
    ("mobilenet-dw 32x112 k3s1", (1, 32, 112, 112), (32, 1, 3, 3), 1, 1),
]
conv_prog = cl.program(K.CONV_SRC)


def ref_conv(x, w, stride, pad):
    """numpy 参考实现（sliding_window_view + einsum），不做 Python 三重循环。"""
    n, cin, h, wd = x.shape
    cout, cg, kh, kw = w.shape
    grp = cin // cg
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))
    win = win[:, :, ::stride, ::stride]                      # (n,cin,OH,OW,kh,kw)
    oh, ow = win.shape[2], win.shape[3]
    out = np.empty((n, cout, oh, ow), np.float32)
    og = cout // grp
    for g in range(grp):
        blk = win[:, g * cg:(g + 1) * cg]                    # (n,cg,oh,ow,kh,kw)
        wg = w[g * og:(g + 1) * og]                          # (og,cg,kh,kw)
        out[:, g * og:(g + 1) * og] = np.einsum(
            "ncijkl,ockl->noij", blk, wg, optimize=True)
    return out


for name, xs, ws, stride, pad in CONV_CASES:
    x = rng.standard_normal(xs).astype(np.float32) * 0.2
    w = rng.standard_normal(ws).astype(np.float32) * 0.1
    group = xs[1] // ws[1]
    ours = ovt = None
    err = cos = None
    try:
        xbuf = cl.buffer(x)
        wbuf = cl.buffer(w)
        OH = (xs[2] + 2 * pad - ws[2]) // stride + 1
        OW = (xs[3] + 2 * pad - ws[3]) // stride + 1
        ybuf = cl.buffer(nbytes=xs[0] * ws[0] * OH * OW * 4, shape=(xs[0], ws[0], OH, OW))
        xh = cl.buffer(x, host_ptr=True)
        out = K.conv2d(cl, x, w, None, stride, pad, conv_prog,
                       wbuf=wbuf, ybuf=ybuf, xbuf=xbuf)
        ref = ref_conv(x, w, stride, pad)
        err = float(np.abs(out - ref).max())
        cos = float((out.ravel() @ ref.ravel()) / (np.linalg.norm(out) * np.linalg.norm(ref)))
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            K.conv2d(cl, x, w, None, stride, pad, conv_prog,
                     wbuf=wbuf, ybuf=ybuf, xbuf=xh, do_read=False)
            ts.append((time.perf_counter() - t0) * 1e6)
        ts.sort()
        kern_us = round(ts[len(ts) // 2], 1)
        ts = []
        for _ in range(10):
            xbuf.write(x)
            t0 = time.perf_counter()
            K.conv2d(cl, x, w, None, stride, pad, conv_prog,
                     wbuf=wbuf, ybuf=ybuf, xbuf=xbuf)
            ts.append((time.perf_counter() - t0) * 1e6)
        ts.sort()
        ours = round(ts[len(ts) // 2], 1)
        xh.release()
        xbuf.release()
        wbuf.release()
        ybuf.release()
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:120]}"
        kern_us = None
    try:
        ovt = round(ov_single("Conv", [xs], ws, [x, w],
                              attrs={"strides": [stride, stride],
                                     "pads": [pad, pad, pad, pad],
                                     "dilations": [1, 1], "group": int(group)}), 1)
    except Exception as e:
        print(f"   [{name}] OV 基线失败: {type(e).__name__}: {str(e)[:160]}")
    add({"name": name, "op": "conv2d", "group": int(group), "kernel_us": kern_us,
         "ours_us": ours, "ov_us": ovt,
         "max_abs": err if isinstance(err, float) else None, "cos": cos,
         "ratio": round(ovt / kern_us, 3) if (ovt and kern_us) else None,
         "ratio_io": round(ovt / ours, 3) if (ovt and ours) else None,
         "verdict": ("KEEP" if ovt / kern_us >= 1.0 else "ROLLBACK") if (ovt and kern_us) else "NO_BASELINE"})

# ---------------- Softmax ----------------
for name, rows, cols in [("whisper-attn 6000x1500", 6000, 1500)]:
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    out = K.softmax(cl, x)
    e = np.exp(x - x.max(-1, keepdims=True))
    ref = e / e.sum(-1, keepdims=True)
    err = float(np.abs(out - ref).max())
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        K.softmax(cl, x)
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    ours = round(ts[len(ts) // 2], 1)
    ovt = round(ov_single("Softmax", [(rows, cols)], None, [x]), 1)
    add({"name": name, "op": "softmax", "max_abs": err, "kernel_us": ours, "ours_us": ours,
         "ov_us": ovt, "ratio": round(ovt / ours, 3),
         "verdict": "KEEP" if ovt / ours >= 1.0 else "ROLLBACK"})

p = os.path.join(ROOT, "bench", "s7_opencl.json")
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved ->", p)
cl.release()
