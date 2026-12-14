"""S7 挂死隔离：每个自检项开独立进程，15s watchdog，逐项写日志。

背景：pytest 和纯脚本都在小形状上把整机卡死（4 次），而生产形状的 benchmark 十几轮
从没卡过。所以必须逐项隔离——一次卡死就能定位到具体是哪个 kernel、哪组形状。

用法：
  python bench/s7_isolate.py            # 逐项跑，带 watchdog
  python bench/s7_isolate.py --one 3    # 只跑第 3 项（被父进程调用）
"""
import subprocess
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
LOG = ROOT + r"\bench\s7_isolate.log"
TOL = 1e-4
WATCHDOG = 15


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


CASES = {
    0: "gemm 64x128x32",
    1: "gemv 1x1000x512",
    2: "conv s2p1 1x8x16x16->16",
    3: "conv k7p3 1x3x28x28->8",
    4: "conv depthwise 1x8x12x12",
    5: "softmax 37x150",
}


def run_one(idx):
    sys.path.insert(0, ROOT)
    from npuforge.cl import CL
    from npuforge.cl import kernels as K

    cl = CL()
    rng = np.random.default_rng(11)
    if idx == 0:
        A = (rng.standard_normal((64, 32)) * 0.1).astype(np.float32)
        B = (rng.standard_normal((32, 128)) * 0.1).astype(np.float32)
        out = K.gemm(cl, A, B, cl.program(K.GEMM_SRC))
        ref = A @ B
    elif idx == 1:
        A = (rng.standard_normal((1, 512)) * 0.1).astype(np.float32)
        B = (rng.standard_normal((512, 1000)) * 0.1).astype(np.float32)
        out = K.gemm(cl, A, B, cl.program(K.GEMM_SRC))
        ref = A @ B
    elif idx == 2:
        x = (rng.standard_normal((1, 8, 16, 16)) * 0.2).astype(np.float32)
        w = (rng.standard_normal((16, 8, 3, 3)) * 0.1).astype(np.float32)
        out = K.conv2d(cl, x, w, None, 2, 1, cl.program(K.CONV_SRC))
        ref = ref_conv(x, w, 2, 1)
    elif idx == 3:
        x = (rng.standard_normal((1, 3, 28, 28)) * 0.2).astype(np.float32)
        w = (rng.standard_normal((8, 3, 7, 7)) * 0.1).astype(np.float32)
        out = K.conv2d(cl, x, w, None, 2, 3, cl.program(K.CONV_SRC))
        ref = ref_conv(x, w, 2, 3)
    elif idx == 4:
        x = (rng.standard_normal((1, 8, 12, 12)) * 0.2).astype(np.float32)
        w = (rng.standard_normal((8, 1, 3, 3)) * 0.1).astype(np.float32)
        out = K.conv2d(cl, x, w, None, 1, 1, cl.program(K.CONV_SRC))
        ref = ref_conv(x, w, 1, 1)
    else:
        x = rng.standard_normal((37, 150)).astype(np.float32)
        out = K.softmax(cl, x, cl.program(K.SOFTMAX_SRC))
        e = np.exp(x - x.max(-1, keepdims=True))
        ref = e / e.sum(-1, keepdims=True)

    err = float(np.abs(out - ref).max())
    print(f"RESULT max_abs={err:.3e} shape={out.shape} ok={err < TOL}", flush=True)
    cl.release()
    return 0 if err < TOL else 2


if len(sys.argv) > 2 and sys.argv[1] == "--one":
    sys.exit(run_one(int(sys.argv[2])))

lines = []
for idx in sorted(CASES):
    print(f"[..] {CASES[idx]}", flush=True)
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, __file__, "--one", str(idx)],
                           capture_output=True, text=True, timeout=WATCHDOG)
        out = (p.stdout or "").strip().splitlines()
        res = out[-1] if out else (p.stderr or "").strip().splitlines()[-1:]
        tag = "PASS" if p.returncode == 0 else "FAIL"
        msg = f"[{tag}] {CASES[idx]}  {(time.perf_counter() - t0):.1f}s  {res}"
        if p.returncode not in (0, 2) and p.stderr:
            msg += "  stderr=" + p.stderr.strip().splitlines()[-1][:120]
    except subprocess.TimeoutExpired:
        msg = f"[HANG] {CASES[idx]}  >{WATCHDOG}s 被 watchdog 杀掉 —— 就是这一项在挂 GPU"
    print(msg, flush=True)
    lines.append(msg)

open(LOG, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n--- summary ---")
print("\n".join(lines))
print("saved ->", LOG)
