"""S7-3：GEMM v2 —— A 转置暂存 + float4 全局载入 + 4-k 一组的内积。

v1 的两个短板（`s7_gemm2.json` + 占用率实验定的）：
  ① A 的全局载入按行跨步（stride K），完全没有合并访存；
  ② 内层每做 1 个 k 就要 8 次标量 LDS（A）+ 1 次向量 LDS（B），2.7 FMA/load，
     而 LDS 和 FMA 抢同一套发射端口。
v2 把 A 以 [行][k] 的转置布局存进 local，使每线程可以 vload4 一次拿到 4 个 k；
内层按 4 个 k 展开，LDS:FMA 变成 8~10:1。

判据：`s7_ffn.py` 的 12 层 FFN 要 ≥1.5 TFLOPS（OV 1.76）。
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
           __global const float* __restrict__ A,
           __global const float* __restrict__ B,
           __global float* __restrict__ C)
{
    // float4 类型化 local，保证 16B 对齐（裸 float 数组不保证，vstore4 会崩）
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

    // 载入 A 一个 k 块：ROWS 行 × BK/4 个 float4，线程沿 k 方向连续 => 合并访存
    const int qa = BK / 4;                       // 每行 float4 数
    const int qb = COLS / 4;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int t = tid; t < ROWS * qa; t += nth) {
            const int r = t / qa;
            const int q = t - r * qa;
            const int gr = row0 + r;
            const int kk = k0 + q * 4;
            float4 v = (float4)(0.0f);
            if (gr < M && kk < K) {
                const __global float* p = A + (long)gr * K + kk;
                if (kk + 3 < K) v = vload4(0, p);
                else { v.x = p[0]; if (kk+1<K) v.y=p[1]; if (kk+2<K) v.z=p[2]; }
            }
            As[r][q] = v;
        }
        // 载入 B 一个 k 块：BK 行 × COLS 列，同样沿 N 连续
        for (int t = tid; t < BK * qb; t += nth) {
            const int kr = t / qb;
            const int q = t - kr * qb;
            const int gc = col0 + q * 4;
            const int k = k0 + kr;
            float4 v = (float4)(0.0f);
            if (k < K) {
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

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = row0 + ly * TM + i;
        if (gr >= M) continue;
#pragma unroll
        for (int j = 0; j < N4; ++j) {
            const int gc = col0 + (lx * N4 + j) * 4;
            if (gc + 3 < N) {
                vstore4(acc[i][j], 0, C + (long)gr * N + gc);
            } else if (gc < N) {
                float tmp[4];
                vstore4(acc[i][j], 0, tmp);
                for (int q = 0; q < 4; ++q)
                    if (gc + q < N) C[(long)gr * N + gc + q] = tmp[q];
            }
        }
    }
}
"""

CONFIGS = [
    dict(TS=16, TM=4, TN=4, BK=16),
    dict(TS=16, TM=4, TN=4, BK=32),
    dict(TS=16, TM=4, TN=8, BK=16),
    dict(TS=16, TM=4, TN=8, BK=32),
    dict(TS=16, TM=8, TN=4, BK=16),
    dict(TS=16, TM=8, TN=4, BK=32),
    dict(TS=16, TM=8, TN=8, BK=16),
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
        row = {"cfg": c, "shapes": []}
        try:
            prog = cl.program(src_of(c))
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            results.append(row)
            print("BUILD FAIL", c, row["error"][:160])
            continue
        for (M, Kd, N) in SHAPES:
            A = rng.randn(M, Kd).astype(np.float32)
            B = rng.randn(Kd, N).astype(np.float32)
            ab, bb = cl.buffer(A), cl.buffer(B)
            cb = cl.buffer(nbytes=M * N * 4, shape=(M, N))
            th, tw = c["TS"] * c["TM"], c["TS"] * c["TN"]
            gsz = (((N + tw - 1) // tw) * c["TS"], ((M + th - 1) // th) * c["TS"])
            ts = []
            try:
                for _ in range(5):
                    t0 = time.perf_counter()
                    prog("gemm2", [M, N, Kd, ab, bb, cb], gsz, (c["TS"], c["TS"]))
                    cl.finish()
                    ts.append((time.perf_counter() - t0) * 1e6)
                dt = statistics.median(ts)
                C = cb.read()
                err = float(np.abs(C - A @ B).max())
                tf = 2 * M * Kd * N / (dt * 1e6)
                row["shapes"].append({"shape": [M, Kd, N], "us": round(dt, 1),
                                      "tflops": round(tf, 4), "max_abs": f"{err:.2e}"})
            except Exception as e:
                row["shapes"].append({"shape": [M, Kd, N], "error": str(e)[:120]})
            for b in (ab, bb, cb):
                b.release()
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))

    best = None
    for r in results:
        vals = [s.get("tflops", 0) for s in r.get("shapes", [])]
        if not vals or not isinstance(vals[0], (int, float)):
            continue
        tf = statistics.mean(vals)
        if best is None or tf > best[1]:
            best = (r["cfg"], round(tf, 4))
    print("BEST:", best)
    with open(r"bench\s7_gemm3.json", "w", encoding="utf-8") as f:
        json.dump({"results": results, "best": best}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
