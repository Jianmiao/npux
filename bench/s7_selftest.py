"""S7 kernel 自检（不依赖 pytest）。

pytest 一跑就把整机卡死，连 `--collect-only` 都超时；而直接跑 python 脚本同一套 kernel
十几次都正常。所以 S7 的数值回归放在这里，pytest 那条路等问题定位后再接回去。

每项都带 flush，哪一项卡住一眼能看出来。
"""
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.cl import CL
from npuforge.cl import kernels as K

TOL = 1e-4
results = []


def check(name, fn):
    print(f"[..] {name}", flush=True)
    t0 = time.perf_counter()
    try:
        err, shape_ok = fn()
        ok = shape_ok and err < TOL
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  max_abs={err:.3e}  "
              f"{(time.perf_counter() - t0) * 1e3:.0f} ms", flush=True)
        results.append((name, ok, err))
    except Exception as e:
        print(f"[FAIL] {name}  {type(e).__name__}: {str(e)[:160]}", flush=True)
        results.append((name, False, str(e)[:160]))


def ref_conv(x, w, stride, pad):
    n, cin, h, wd = x.shape
    cout, cg, kh, kw = w.shape
    grp = cin // cg
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))
    win = win[:, :, ::stride, ::stride]
    oh, ow = win.shape[2], win.shape[3]
    out = np.empty((n, cout, oh, ow), np.float32)
    og = cout // grp
    for g in range(grp):
        out[:, g * og:(g + 1) * og] = np.einsum(
            "ncijkl,ockl->noij", win[:, g * cg:(g + 1) * cg],
            w[g * og:(g + 1) * og], optimize=True)
    return out


cl = CL()
print(f"CL: {cl.platform_name} / {cl.device_name}", flush=True)
rng = np.random.default_rng(11)
gemm_prog = cl.program(K.GEMM_SRC)
conv_prog = cl.program(K.CONV_SRC)
soft_prog = cl.program(K.SOFTMAX_SRC)
print("两个 program 编译完成", flush=True)


def t_gemm():
    A = (rng.standard_normal((64, 32)) * 0.1).astype(np.float32)
    B = (rng.standard_normal((32, 128)) * 0.1).astype(np.float32)
    out = K.gemm(cl, A, B, gemm_prog)
    ref = A @ B
    return float(np.abs(out - ref).max()), out.shape == ref.shape


def t_gemv():
    A = (rng.standard_normal((1, 512)) * 0.1).astype(np.float32)
    B = (rng.standard_normal((512, 1000)) * 0.1).astype(np.float32)
    out = K.gemm(cl, A, B, gemm_prog)
    ref = A @ B
    return float(np.abs(out - ref).max()), out.shape == ref.shape


def t_conv():
    x = (rng.standard_normal((1, 8, 16, 16)) * 0.2).astype(np.float32)
    w = (rng.standard_normal((16, 8, 3, 3)) * 0.1).astype(np.float32)
    out = K.conv2d(cl, x, w, None, 2, 1, conv_prog)
    ref = ref_conv(x, w, 2, 1)
    return float(np.abs(out - ref).max()), out.shape == ref.shape


def t_conv_pad3():
    x = (rng.standard_normal((1, 3, 28, 28)) * 0.2).astype(np.float32)
    w = (rng.standard_normal((8, 3, 7, 7)) * 0.1).astype(np.float32)
    out = K.conv2d(cl, x, w, None, 2, 3, conv_prog)
    ref = ref_conv(x, w, 2, 3)
    return float(np.abs(out - ref).max()), out.shape == ref.shape


def t_conv_dw():
    x = (rng.standard_normal((1, 8, 12, 12)) * 0.2).astype(np.float32)
    w = (rng.standard_normal((8, 1, 3, 3)) * 0.1).astype(np.float32)
    out = K.conv2d(cl, x, w, None, 1, 1, conv_prog)
    ref = ref_conv(x, w, 1, 1)
    return float(np.abs(out - ref).max()), out.shape == ref.shape


def t_softmax():
    x = rng.standard_normal((37, 150)).astype(np.float32)
    out = K.softmax(cl, x, soft_prog)
    e = np.exp(x - x.max(-1, keepdims=True))
    ref = e / e.sum(-1, keepdims=True)
    return float(np.abs(out - ref).max()), np.allclose(out.sum(-1), 1.0, atol=1e-5)


for nm, fn in (("gemm 64x128x32", t_gemm), ("gemv 1x1000x512", t_gemv),
               ("conv s2p1", t_conv), ("conv k7p3", t_conv_pad3),
               ("conv depthwise", t_conv_dw), ("softmax 37x150", t_softmax)):
    check(nm, fn)

bad = [r for r in results if not r[1]]
print(f"\n{len(results) - len(bad)}/{len(results)} PASS", flush=True)
cl.release()
sys.exit(1 if bad else 0)
