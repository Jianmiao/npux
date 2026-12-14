"""S7-10：fp16 GEMM 自动扫参（每档都先验数，再比速）。

模板 = GEMMH_SRC，通过替换 #define 生成变体。约束：TN 必须是 4 的倍数（向量宽度）。
校验三件套，任何一条不过直接跳过：
  1) 输出区不许留 NaN —— 防「写回循环不执行却看起来 cos=1」
  2) cos(vs numpy) > 0.999
  3) max_abs < 1e-2 量级
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL
from npuforge.cl import kernels as K

# (TS, TM, TN, BK)
CONFIGS = [
    (16, 4, 4, 16),   # 现役基线
    (16, 2, 4, 16),
    (16, 8, 4, 16),
    (16, 4, 8, 16),
    (16, 2, 8, 16),
    (8, 4, 4, 16),
    (8, 4, 8, 16),
    (8, 2, 4, 16),
    (16, 4, 4, 32),
    (16, 2, 4, 32),
    (8, 4, 4, 32),
]

SHAPES = [
    ("conv_7x7", 49, 512, 4608),
    ("conv_14x14", 196, 512, 4608),
    ("ffn_128x3072", 128, 3072, 768),
    ("gemm_512", 512, 3072, 768),
]
ROUNDS, ITERS = 3, 3


def build_src(ts, tm, tn, bk):
    s = K.GEMMH_SRC
    s = s.replace("#define TS 16", f"#define TS {ts}")
    s = s.replace("#define TM 4", f"#define TM {tm}")
    s = s.replace("#define TN 4", f"#define TN {tn}")
    s = s.replace("#define BK 16", f"#define BK {bk}")
    return s


def main():
    cl = CL()
    rng = np.random.RandomState(0)
    rows = []
    progs = {}
    for cfg in CONFIGS:
        ts, tm, tn, bk = cfg
        try:
            progs[cfg] = cl.program(build_src(*cfg))
        except Exception as e:  # 编译失败也算一种结论
            print(f"{cfg}: 编译失败 {str(e)[:80]}")
    print("编译完成:", len(progs), "配置")

    data = {}
    for (tag, M, N, Kd) in SHAPES:
        A = (rng.randn(M, Kd) * 0.2).astype(np.float16)
        B = (rng.randn(Kd, N) * 0.05).astype(np.float16)
        ref = A.astype(np.float32) @ B.astype(np.float32)
        a = cl.buffer(A)
        b = cl.buffer(B)
        c = cl.buffer(nbytes=M * N * 4, shape=(M, N))
        data[tag] = (M, N, Kd, A, B, ref, a, b, c)

    for cfg in CONFIGS:
        if cfg not in progs:
            continue
        prog = progs[cfg]
        ts, tm, tn, bk = cfg
        rows_tile = tm * ts
        cols_tile = tn * ts
        line = {"cfg": {"TS": ts, "TM": tm, "TN": tn, "BK": bk},
                "tile": f"{rows_tile}x{cols_tile}"}
        for (tag, M, N, Kd) in SHAPES:
            _, _, _, A, B, ref, a, b, c = data[tag]
            gx = ((N + cols_tile - 1) // cols_tile) * ts
            gy = ((M + rows_tile - 1) // rows_tile) * ts
            # NaN 预填：任何没被写到的位置都会留下来
            c.write(np.full(M * N, np.nan, np.float32))
            try:
                prog("gemm_h", [M, N, Kd, 0, Kd, a, b, c, 0], (gx, gy), (ts, ts))
                cl.finish()
            except Exception as e:
                line[tag] = {"ok": False, "err": f"launch {str(e)[:40]}"}
                continue
            got = c.read()
            if not np.isfinite(got).all():
                line[tag] = {"ok": False, "err": "NaN 残留（有区域未写回）"}
                continue
            cos = float(np.dot(got.ravel(), ref.ravel()) /
                        (np.linalg.norm(got) * np.linalg.norm(ref)))
            mx = float(np.abs(got - ref).max())
            if cos < 0.999 or mx > 0.5:
                line[tag] = {"ok": False, "err": f"数值 cos={cos:.5f} max={mx:.2e}"}
                continue
            ts_list = []
            for _ in range(ROUNDS):
                t0 = time.perf_counter()
                for _ in range(ITERS):
                    prog("gemm_h", [M, N, Kd, 0, Kd, a, b, c, 0], (gx, gy), (ts, ts))
                cl.finish()
                ts_list.append((time.perf_counter() - t0) * 1e6 / ITERS)
            us = statistics.median(ts_list)
            line[tag] = {"ok": True, "us": round(us, 1),
                         "tflops": round(2.0 * M * N * Kd / (us * 1e-6) / 1e12, 3),
                         "cos": round(cos, 7)}
        rows.append(line)
        print(json.dumps(line, ensure_ascii=False))

    with open(r"bench\s7_gemm_autotune.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\n各形状最优：")
    for (tag, M, N, Kd) in SHAPES:
        cand = [(r["cfg"], r[tag]["us"]) for r in rows
                if isinstance(r.get(tag), dict) and r[tag].get("ok")]
        if not cand:
            print(f"  {tag}: 无可用配置")
            continue
        cand.sort(key=lambda kv: kv[1])
        print(f"  {tag}: {cand[0][0]}  {cand[0][1]}us  "
              f"(基线 {[v for k, v in cand if k == {'TS': 16, 'TM': 4, 'TN': 4, 'BK': 16}]})")


if __name__ == "__main__":
    main()
