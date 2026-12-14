"""S7-3：GEMM v2 + split-K。

M=128、N=3072、64x64 分块只有 48 个 work-group，112 个 CU 有一半空转 —— 这是
1.05 TFLOPS 的结构性上限（48/112 ≈ 43% of peak ≈ 1.5）。把 K 拆成 S 份：
work-group 数 × S，代价是多一块 partial 输出 + 一个 reduce kernel。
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
#define ROWS (TS * TM)
#define COLS (TS * TN)

__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm2(const int M, const int N, const int K,
           const int kbeg, const int kend,
           __global const float* __restrict__ A,
           __global const float* __restrict__ B,
           __global float* __restrict__ C,
           const int cbase)
{
    __local float4 As[ROWS][BK / 4];
    __local float4 Bs[BK / 4][COLS / 4];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * TS + lx;
    const int nth = TS * TS;

    const int row0 = get_group_id(1) * ROWS;
    const int col0 = get_group_id(0) * COLS;

    float4 acc[TM][N4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < N4; ++j) acc[i][j] = (float4)(0.0f);

    const int qa = BK / 4;
    const int qb = COLS / 4;

    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        for (int t = tid; t < ROWS * qa; t += nth) {
            const int r = t / qa;
            const int q = t - r * qa;
            const int gr = row0 + r;
            const int kk = k0 + q * 4;
            float4 v = (float4)(0.0f);
            if (gr < M && kk < kend) {
                const __global float* p = A + (long)gr * K + kk;
                if (kk + 3 < kend) v = vload4(0, p);
                else { v.x = p[0]; if (kk+1<kend) v.y=p[1]; if (kk+2<kend) v.z=p[2]; }
            }
            As[r][q] = v;
        }
        for (int t = tid; t < BK * qb; t += nth) {
            const int kr = t / qb;
            const int q = t - kr * qb;
            const int gc = col0 + q * 4;
            const int k = k0 + kr;
            float4 v = (float4)(0.0f);
            if (k < kend) {
                if (gc + 3 < N) v = vload4(0, B + (long)k * N + gc);
                else if (gc < N) {
                    const __global float* p = B + (long)k * N + gc;
                    v.x = p[0]; if (gc+1<N) v.y=p[1]; if (gc+2<N) v.z=p[2];
                }
            }
            Bs[kr][q] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            float4 a[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[ly * TM + i][k4];
#pragma unroll
            for (int j = 0; j < N4; ++j) {
                const int c = lx * N4 + j;
                const float4 b0 = Bs[k4 * 4 + 0][c];
                const float4 b1 = Bs[k4 * 4 + 1][c];
                const float4 b2 = Bs[k4 * 4 + 2][c];
                const float4 b3 = Bs[k4 * 4 + 3][c];
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    acc[i][j] += (float4)(a[i].x) * b0 + (float4)(a[i].y) * b1
                               + (float4)(a[i].z) * b2 + (float4)(a[i].w) * b3;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const long off = (long)cbase * M * N;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = row0 + ly * TM + i;
        if (gr >= M) continue;
#pragma unroll
        for (int j = 0; j < N4; ++j) {
            const int gc = col0 + (lx * N4 + j) * 4;
            if (gc + 3 < N) {
                vstore4(acc[i][j], 0, C + off + (long)gr * N + gc);
            } else if (gc < N) {
                float tmp[4];
                vstore4(acc[i][j], 0, tmp);
                for (int q = 0; q < 4; ++q)
                    if (gc + q < N) C[off + (long)gr * N + gc + q] = tmp[q];
            }
        }
    }
}

__kernel void reduce_n(__global const float* __restrict__ W, __global float* __restrict__ C,
                       const int total, const int nsplit)
{
    const int i = get_global_id(0);
    if (i >= total) return;
    float s = 0.0f;
    for (int s2 = 0; s2 < nsplit; ++s2) s += W[(long)s2 * total + i];
    C[i] = s;
}
"""

CONFIGS = [
    dict(TS=16, TM=4, TN=4, BK=16),
    dict(TS=16, TM=4, TN=4, BK=32),
    dict(TS=16, TM=8, TN=4, BK=16),
]

SHAPES = [(128, 768, 3072), (128, 3072, 768), (512, 768, 3072)]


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
        prog = cl.program(src_of(c))
        for (M, Kd, N) in SHAPES:
            A = rng.randn(M, Kd).astype(np.float32)
            B = rng.randn(Kd, N).astype(np.float32)
            ab, bb = cl.buffer(A), cl.buffer(B)
            for split in (1, 2, 3, 4):
                wb = cl.buffer(nbytes=split * M * N * 4, shape=(split, M, N))
                cb = cl.buffer(nbytes=M * N * 4, shape=(M, N))
                tb = cl.buffer(nbytes=M * N * 4, shape=(M, N))
                th, tw = c["TS"] * c["TM"], c["TS"] * c["TN"]
                gsz = (((N + tw - 1) // tw) * c["TS"], ((M + th - 1) // th) * c["TS"])
                kper = (Kd + split - 1) // split
                kper = ((kper + c["BK"] - 1) // c["BK"]) * c["BK"]
                ts = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    for s in range(split):
                        kb = min(s * kper, Kd)
                        ke = min(kb + kper, Kd)
                        prog("gemm2", [M, N, Kd, kb, ke, ab, bb, wb, s], gsz,
                             (c["TS"], c["TS"]))
                    if split >= 1:
                        prog("reduce_n", [wb, cb, M * N, split],
                             (((M * N + 255) // 256) * 256,), (256,))
                    cl.finish()
                    ts.append((time.perf_counter() - t0) * 1e6)
                dt = statistics.median(ts)
                C = cb.read()
                err = float(np.abs(C - A @ B).max())
                tf = 2 * M * Kd * N / (dt * 1e6)
                row = {"cfg": c["TN"], "TM": c["TM"], "BK": c["BK"], "shape": [M, Kd, N],
                       "split": split, "us": round(dt, 1), "tflops": round(tf, 3),
                       "max_abs": f"{err:.1e}"}
                results.append(row)
                print(json.dumps(row, ensure_ascii=False))
                for b in (wb, cb, tb):
                    b.release()
            for b in (ab, bb):
                b.release()

    ok = [r for r in results if float(r["max_abs"].replace("e", "e")) < 1.0]
    best = max(ok, key=lambda r: r["tflops"]) if ok else None
    print("BEST:", best)
    with open(r"bench\s7_gemm4.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "best": best}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
