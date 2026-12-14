"""S7-3：GEMM v2 + 双缓冲（寄存器预取）+ split-K。

v2 目前 1.32 TFLOPS（M=128, split2），OV 1.76。差距在「载入—计算」严格串行：
每个 k 块都是 载入 → barrier → 计算 → barrier。这里改成
    载入(寄存器) → 计算(当前 local) → barrier → 存 local(另一块) → barrier
让全局访存延迟藏在计算里。

A 块 64 行 × BK/4 个 float4 = 256 个 float4，正好 256 线程一人一个；
B 块 BK×COLS/4 个 float4，BK=16 时 64 个，只前 64 个线程参与。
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
void gemm_db(const int M, const int N, const int K,
             const int kbeg, const int kend,
             __global const float* __restrict__ A,
             __global const float* __restrict__ B,
             __global float* __restrict__ C,
             const int cbase)
{
    __local float4 As[2][ROWS][BK / 4];
    __local float4 Bs[2][BK / 4][COLS / 4];

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * TS + lx;
    const int nth = TS * TS;

    const int row0 = get_group_id(1) * ROWS;
    const int col0 = get_group_id(0) * COLS;
    const int qa = BK / 4;          // 每行 float4 数
    const int qb = COLS / 4;
    const int nA = ROWS * qa;       // A 块 float4 总数
    const int nB = BK * qb;         // B 块 float4 总数

    float4 acc[TM][N4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < N4; ++j) acc[i][j] = (float4)(0.0f);

    // 第 0 块：直接载入 local
    {
        const int ra = tid, q = ra % qa, r = ra / qa;
        const int gr = row0 + r, kk = kbeg + q * 4;
        float4 v = (float4)(0.0f);
        if (tid < nA && gr < M && kk < kend) {
            const __global float* p = A + (long)gr * K + kk;
            if (kk + 3 < kend) v = vload4(0, p);
            else { v.x = p[0]; if (kk+1<kend) v.y=p[1]; if (kk+2<kend) v.z=p[2]; }
        }
        if (tid < nA) As[0][r][q] = v;

        const int rb = tid;
        const int kb = rb / qb, q2 = rb - kb * qb;
        const int gc = col0 + q2 * 4, k2 = kbeg + kb;
        float4 v2 = (float4)(0.0f);
        if (rb < nB && k2 < kend) {
            if (gc + 3 < N) v2 = vload4(0, B + (long)k2 * N + gc);
            else if (gc < N) {
                const __global float* p = B + (long)k2 * N + gc;
                v2.x = p[0]; if (gc+1<N) v2.y=p[1]; if (gc+2<N) v2.z=p[2];
            }
        }
        if (rb < nB) Bs[0][kb][q2] = v2;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int cur = 0;
    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        const int kn = k0 + BK;
        const int nxt = 1 - cur;

        // 先把下一块读进寄存器（不写 local，避免和当前块的计算抢 local）
        float4 prA = (float4)(0.0f), prB = (float4)(0.0f);
        const int ra = tid, q = ra % qa, r = ra / qa;
        if (tid < nA) {
            const int gr = row0 + r, kk = kn + q * 4;
            if (gr < M && kk < kend) {
                const __global float* p = A + (long)gr * K + kk;
                if (kk + 3 < kend) prA = vload4(0, p);
                else { prA.x = p[0]; if (kk+1<kend) prA.y=p[1]; if (kk+2<kend) prA.z=p[2]; }
            }
        }
        const int rb = tid;
        if (rb < nB) {
            const int kb = rb / qb, q2 = rb - kb * qb;
            const int gc = col0 + q2 * 4, k2 = kn + kb;
            if (k2 < kend) {
                if (gc + 3 < N) prB = vload4(0, B + (long)k2 * N + gc);
                else if (gc < N) {
                    const __global float* p = B + (long)k2 * N + gc;
                    prB.x = p[0]; if (gc+1<N) prB.y=p[1]; if (gc+2<N) prB.z=p[2];
                }
            }
        }

        // 计算当前块
#pragma unroll
        for (int k4 = 0; k4 < BK / 4; ++k4) {
            float4 a[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[cur][ly * TM + i][k4];
#pragma unroll
            for (int j = 0; j < N4; ++j) {
                const int c = lx * N4 + j;
                const float4 b0 = Bs[cur][k4 * 4 + 0][c];
                const float4 b1 = Bs[cur][k4 * 4 + 1][c];
                const float4 b2 = Bs[cur][k4 * 4 + 2][c];
                const float4 b3 = Bs[cur][k4 * 4 + 3][c];
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    acc[i][j] += (float4)(a[i].x) * b0 + (float4)(a[i].y) * b1
                               + (float4)(a[i].z) * b2 + (float4)(a[i].w) * b3;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 落盘下一块
        if (kn < kend) {
            if (tid < nA) As[nxt][r][q] = prA;
            if (tid < nB) Bs[nxt][rb / qb][rb % qb] = prB;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        cur = nxt;
    }

    const long off = (long)cbase * M * N;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = row0 + ly * TM + i;
        if (gr >= M) continue;
#pragma unroll
        for (int j = 0; j < N4; ++j) {
            const int gc = col0 + (lx * N4 + j) * 4;
            if (gc + 3 < N) vstore4(acc[i][j], 0, C + off + (long)gr * N + gc);
            else if (gc < N) {
                float tmp[4];
                vstore4(acc[i][j], 0, tmp);
                for (int q3 = 0; q3 < 4; ++q3)
                    if (gc + q3 < N) C[off + (long)gr * N + gc + q3] = tmp[q3];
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
    dict(TS=16, TM=8, TN=4, BK=16),
    dict(TS=16, TM=4, TN=4, BK=32),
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
        try:
            prog = cl.program(src_of(c))
        except Exception as e:
            print("BUILD FAIL", c, str(e)[:200])
            continue
        for (M, Kd, N) in SHAPES:
            A = rng.randn(M, Kd).astype(np.float32)
            B = rng.randn(Kd, N).astype(np.float32)
            ab, bb = cl.buffer(A), cl.buffer(B)
            for split in (1, 2):
                wb = cl.buffer(nbytes=split * M * N * 4, shape=(split, M, N))
                cb = cl.buffer(nbytes=M * N * 4, shape=(M, N))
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
                        prog("gemm_db", [M, N, Kd, kb, ke, ab, bb, wb, s], gsz,
                             (c["TS"], c["TS"]))
                    prog("reduce_n", [wb, cb, M * N, split],
                         (((M * N + 255) // 256) * 256,), (256,))
                    cl.finish()
                    ts.append((time.perf_counter() - t0) * 1e6)
                dt = statistics.median(ts)
                C = cb.read()
                err = float(np.abs(C - A @ B).max())
                tf = 2 * M * Kd * N / (dt * 1e6)
                row = {"TM": c["TM"], "TN": c["TN"], "BK": c["BK"], "shape": [M, Kd, N],
                       "split": split, "us": round(dt, 1), "tflops": round(tf, 3),
                       "max_abs": f"{err:.1e}"}
                results.append(row)
                print(json.dumps(row, ensure_ascii=False))
                for b in (wb, cb):
                    b.release()
            for b in (ab, bb):
                b.release()

    ok = [r for r in results if float(r["max_abs"]) < 1.0]
    best = max(ok, key=lambda r: r["tflops"]) if ok else None
    print("BEST:", best)
    with open(r"bench\s7_gemm6.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "best": best}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
