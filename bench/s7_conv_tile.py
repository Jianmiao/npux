"""S7-13：卷积 GEMM 的 tile 形状扫参（TM/TN × ksplit），层级别计时。

load:FMA 由 TM/TN 决定：TM=4,TN=4 是 1:2；TM=8,TN=4 是 1:2.67；TM=8,TN=8 是 1:4。
ksplit 按「每组约 64 个工作组」补，保证不是靠堆 split 换来的假加速。
"""
import json
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl.kernels import GEMM2_SRC, GEMMO_SK_SRC, IM2COLH_SRC, IM2COL_SRC, _round

CFGS = [(56, 128, 128), (28, 256, 256), (14, 512, 512), (7, 512, 512)]
TILES = [(4, 4), (4, 8), (8, 4), (8, 8)]
TARGET_GROUPS = 64
KH = KW = 3

cl = CL()
pim = cl.program(IM2COLH_SRC)
pre = cl.program(GEMM2_SRC)
pout = cl.program(IM2COL_SRC)

progs = {}
for tm, tn in TILES:
    src = GEMMO_SK_SRC.replace("@TM@", str(tm)).replace("#define TN 4", f"#define TN {tn}")
    progs[(tm, tn)] = cl.program(src)

res = []
for H, Cin, Cout in CFGS:
    stride, pad = 1, 1
    OH = OW = H
    M = OH * OW
    ksz = Cin * KH * KW
    rng = np.random.RandomState(0)
    x = (rng.randn(1, Cin, H, H) * 0.2).astype(np.float16)
    w = (rng.randn(Cout, Cin, KH, KW) * 0.1).astype(np.float16)
    xb = cl.buffer(x)
    wtb = cl.buffer(np.ascontiguousarray(w.astype(np.float32).reshape(Cout, ksz).T.astype(np.float16)))
    colb = cl.buffer(nbytes=M * ksz * 2, shape=(M, ksz))
    gbuf = cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))
    ws = cl.buffer(nbytes=32 * M * Cout * 4, shape=(32, M, Cout))
    yout = cl.buffer(nbytes=M * Cout * 4, shape=(1, Cout, OH, OW))

    row = {"H": H, "M": M, "Cout": Cout, "ksz": ksz}
    best = None
    for tm, tn in TILES:
        rows, cols = 16 * tm, 16 * tn
        gx = ((Cout + cols - 1) // cols) * 16
        gy = ((M + rows - 1) // rows) * 16
        g1 = (gx // 16) * (gy // 16)
        ks = max(1, min(16, round(TARGET_GROUPS / g1)))
        ks = min(ks, ksz // 32)
        pg = progs[(tm, tn)]

        def once():
            pim("im2col_h", [xb, colb, Cin, H, H, KH, KW, stride, pad, OH, OW, ksz, M * ksz],
                (_round(M * ksz, 256),), (256,))
            tg = ws if ks > 1 else gbuf
            pg("gemm_sk", [M, Cout, ksz, ks, colb, wtb, tg], (gx, gy, ks), (16, 16, 1))
            if ks > 1:
                pre("reduce_n", [ws, gbuf, M * Cout, ks], (_round(M * Cout, 256),), (256,))
            pout("col2im_out", [gbuf, None, None, yout, Cout, OH, OW, M * Cout, 0],
                 (_round(M * Cout, 256),), (256,))

        yout.write(np.full((1, Cout, OH, OW), np.nan, np.float32))
        once()
        cl.finish()
        got = yout.read()
        bad = int((~np.isfinite(got)).sum())
        once()
        cl.finish()
        t0 = time.perf_counter()
        for _ in range(6):
            once()
        cl.finish()
        us = (time.perf_counter() - t0) / 6 * 1e6
        tag = f"tm{tm}_tn{tn}_ks{ks}"
        row[tag] = {"us": round(us, 1), "groups": g1 * ks, "nan": bad,
                    "tflops": round(2 * M * Cout * ksz / us / 1e6, 2)}
        if bad == 0 and (best is None or us < row[best]["us"]):
            best = tag
        print(json.dumps({"H": H, "tile": f"{tm}x{tn}", "ks": ks, "groups": g1 * ks,
                          "us": round(us, 1), "nan": bad,
                          "tflops": round(2 * M * Cout * ksz / us / 1e6, 2)}, ensure_ascii=False))
    row["best"] = best
    res.append(row)

json.dump(res, open("bench/s7_conv_tile.json", "w"), indent=1)
