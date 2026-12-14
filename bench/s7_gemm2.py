"""S7-2：GEMM 分块扫参，用 FFN 真实形状（128x768x3072 / 128x3072x768）。

判据：TFLOPS（本机 fp32 峰值 3.50），以及改完 s7_ffn.py 的 ratio 能不能抬到 OV 之上。
每个配置单独编译、单独计时，取 5 轮中位数。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL

TMPL = r"""
#define TS __TS__
#define TM __TM__
#define TN __TN__
#define BK __BK__
#define N4 (TN / 4)

__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm(const int M, const int N, const int K,
          __global const float* __restrict__ A,
          __global const float* __restrict__ B,
          __global float* __restrict__ C)
{
    __local float As[BK][TS * TM];
    __local float Bs[BK][TS * TN];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * TS + lx;
    const int nth = TS * TS;

    const int row0 = get_group_id(1) * (TS * TM);
    const int col0 = get_group_id(0) * (TS * TN);

    float4 acc[TM][N4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < N4; ++j) acc[i][j] = (float4)(0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int t = tid; t < BK * TS * TM; t += nth) {
            const int kr = t / (TS * TM);
            const int c = t - kr * (TS * TM);
            const int gr = row0 + c;
            As[kr][c] = (gr < M && k0 + kr < K) ? A[(long)gr * K + k0 + kr] : 0.0f;
        }
        for (int t = tid; t < BK * TS * TN; t += nth) {
            const int kr = t / (TS * TN);
            const int c = t - kr * (TS * TN);
            const int gc = col0 + c;
            Bs[kr][c] = (k0 + kr < K && gc < N) ? B[(long)(k0 + kr) * N + gc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float af[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = As[k][ly * TM + i];
#pragma unroll
            for (int j = 0; j < N4; ++j) {
                const float4 b = vload4(0, &Bs[k][lx * TN + 4 * j]);
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    acc[i][j] = fma((float4)(af[i]), b, acc[i][j]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = row0 + ly * TM + i;
        if (gr >= M) continue;
        const int gc = col0 + lx * TN;
#pragma unroll
        for (int j = 0; j < N4; ++j) {
            if (gc + 4 * j + 3 < N) {
                vstore4(acc[i][j], 0, &C[(long)gr * N + gc + 4 * j]);
            } else {
                float tmp[4];
                vstore4(acc[i][j], 0, tmp);
                for (int q = 0; q < 4; ++q)
                    if (gc + 4 * j + q < N) C[(long)gr * N + gc + 4 * j + q] = tmp[q];
            }
        }
    }
}
"""

CONFIGS = [
    dict(TS=16, TM=8, TN=4, BK=16),    # 上一轮最佳
    dict(TS=16, TM=4, TN=16, BK=16),
    dict(TS=8, TM=4, TN=16, BK=16),
    dict(TS=8, TM=4, TN=8, BK=16),
    dict(TS=8, TM=4, TN=8, BK=32),
    dict(TS=8, TM=8, TN=8, BK=16),
    dict(TS=16, TM=2, TN=16, BK=16),
]

SHAPES = [(128, 768, 3072), (128, 3072, 768)]


def src_of(c):
    s = TMPL
    for k, v in c.items():
        s = s.replace(f"__{k}__", str(v))
    return s


def main():
    cl = CL()
    rng = np.random.RandomState(0)
    results = []
    for c in CONFIGS:
        row = {"cfg": c, "shapes": []}
        try:
            prog = cl.program(src_of(c))
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            results.append(row)
            print(row["error"], c)
            continue
        for (M, K, N) in SHAPES:
            A = rng.randn(M, K).astype(np.float32)
            B = rng.randn(K, N).astype(np.float32)
            ab, bb = cl.buffer(A), cl.buffer(B)
            cb = cl.buffer(nbytes=M * N * 4, shape=(M, N))
            ts, ts_p = c["TS"], c["TS"] * c["TM"]
            tsc = c["TS"] * c["TN"]
            gsz = (((N + tsc - 1) // tsc) * ts, ((M + ts_p - 1) // ts_p) * ts)
            ts_list = []
            for _ in range(5):
                t0 = time.perf_counter()
                prog("gemm", [M, N, K, ab, bb, cb], gsz, (ts, ts))
                cl.finish()
                ts_list.append((time.perf_counter() - t0) * 1e6)
            dt = statistics.median(ts_list)
            C = cb.read()
            err = float(np.abs(C - A @ B).max())
            tf = 2 * M * K * N / (dt * 1e6)
            row["shapes"].append({"shape": (M, K, N), "us": round(dt, 1),
                                  "tflops": round(tf, 4), "max_abs": f"{err:.2e}"})
            for b in (ab, bb, cb):
                b.release()
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))

    best = None
    for r in results:
        if "shapes" not in r or not r["shapes"]:
            continue
        tf = statistics.mean(s["tflops"] for s in r["shapes"])
        if best is None or tf > best[1]:
            best = (r["cfg"], tf)
    print("BEST:", best)
    with open(r"bench\s7_gemm2.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "best": best}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
