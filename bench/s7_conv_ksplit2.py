"""S7-12：卷积层 split-K 按 occupancy 扫参。

直接复刻生产路径的四段：im2col_h → gemm_o/gemm_h × ksplit → reduce_n → col2im_out(epilogue)。
每个形状扫 ksplit 1/2/4/8/16/32，用 numpy 卷积对拍，只认同轮内比值。
"""
import json
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl.kernels import GEMM2_SRC, IM2COLH_SRC, IM2COL_SRC
from npuforge.cl.kernels import GEMMO_TM4_SRC, GEMMO_TM8_SRC
from npuforge.cl.kernels import _round

# (H, Cin, Cout, kh, stride) -> 覆盖 resnet18 的四类 3x3
CFGS = [
    (56, 128, 128, 3, 1),
    (28, 256, 256, 3, 1),
    (14, 512, 512, 3, 1),
    (7, 512, 512, 3, 1),
]
KW = 3


def run_case(cl, H, Cin, Cout, kh, stride, ksplits, progs):
    OH = OW = (H + 2 * (kh // 2) - kh) // stride + 1
    M, N = OH * OW, 1
    ksz = Cin * kh * KW
    pad = kh // 2
    rng = np.random.RandomState(0)
    x = (rng.randn(N, Cin, H, H) * 0.2).astype(np.float16)
    w = (rng.randn(Cout, Cin, kh, KW) * 0.1).astype(np.float16)

    # numpy 参照（fp32）
    xf = np.zeros((N, Cin, H + 2 * pad, H + 2 * pad), np.float32)
    xf[:, :, pad:pad + H, pad:pad + H] = x.astype(np.float32)
    ref = np.zeros((N * OH * OW, Cout), np.float32)
    for oy in range(OH):
        for ox in range(OW):
            patch = xf[:, :, oy * stride:oy * stride + kh, ox * stride:ox * stride + KW]
            ref[oy * OW + ox] = np.tensordot(patch, w.astype(np.float32),
                                             axes=([1, 2, 3], [1, 2, 3])).ravel()

    xb = cl.buffer(x)
    wt = np.ascontiguousarray(w.astype(np.float32).reshape(Cout, ksz).T.astype(np.float16))
    wtb = cl.buffer(wt)
    colb = cl.buffer(nbytes=M * ksz * 2, shape=(M, ksz))
    gbuf = cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))
    kmax = max(ksplits)
    ws = cl.buffer(nbytes=kmax * M * Cout * 4, shape=(kmax, M, Cout))
    yout = cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))

    pim = progs["im2col"]
    pre = progs["reduce"]
    pout = progs["col2im"]
    rows, cols = (64, 64) if M <= 64 else (128, 64)
    pg = progs["tm4"] if M <= 64 else progs["tm8"]

    out = {"H": H, "M": M, "Cout": Cout, "ksz": ksz, "groups1": None}
    base = None
    for ks in ksplits:
        gx = ((Cout + cols - 1) // cols) * 16
        gy = ((M + rows - 1) // rows) * 16
        groups = (gx // 16) * (gy // 16)
        out["groups1"] = groups

        def once():
            pim("im2col_h", [xb, colb, Cin, H, H, kh, KW, stride, pad,
                             OH, OW, ksz, M * ksz],
                (_round(M * ksz, 256),), (256,))
            if ks > 1:
                kper = ((ksz + ks - 1) // ks + 15) // 16 * 16
                for s2 in range(ks):
                    kb = min(s2 * kper, ksz)
                    ke = min(kb + kper, ksz)
                    if kb >= ke:
                        break
                    pg("gemm_o", [M, Cout, ksz, kb, ke, colb, wtb, ws, s2], (gx, gy), (16, 16))
                pre("reduce_n", [ws, gbuf, M * Cout, ks], (_round(M * Cout, 256),), (256,))
            else:
                pg("gemm_o", [M, Cout, ksz, 0, ksz, colb, wtb, gbuf, 0], (gx, gy), (16, 16))
            pout("col2im_out", [gbuf, None, None, yout, Cout, OH, OW, M * Cout, 0],
                 (_round(M * Cout, 256),), (256,))

        yout.write(np.full((M, Cout), np.nan, np.float32))
        once()
        cl.finish()
        got = yout.read()
        cos = float(np.dot(got.ravel(), ref.ravel()) /
                    (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        once()
        cl.finish()
        n = 6
        t0 = time.perf_counter()
        for _ in range(n):
            once()
        cl.finish()
        us = (time.perf_counter() - t0) / n * 1e6
        if base is None:
            base = us
        out[f"ks{ks}"] = {"us": round(us, 1), "cos": round(cos, 6),
                          "groups": groups * ks, "speedup": round(base / us, 3)}
        print(json.dumps({"H": H, "ksz": ksz, "ksplit": ks, "groups": groups * ks,
                          "us": round(us, 1), "cos": round(cos, 6),
                          "vs_ks1": round(base / us, 3)}, ensure_ascii=False))
    return out


cl = CL()
progs = {
    "im2col": cl.program(IM2COLH_SRC),
    "reduce": cl.program(GEMM2_SRC),
    "col2im": cl.program(IM2COL_SRC),
    "tm4": cl.program(GEMMO_TM4_SRC),
    "tm8": cl.program(GEMMO_TM8_SRC),
}
allres = []
for H, Cin, Cout, kh, stride in CFGS:
    allres.append(run_case(cl, H, Cin, Cout, kh, stride, [1, 2, 4, 8, 16, 32], progs))

json.dump(allres, open("bench/s7_conv_ksplit2.json", "w"), indent=1)
