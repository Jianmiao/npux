"""S7 调参：GEMM 分块形态扫描 + softmax 局部尺寸，单形状快速筛。

GEMM v2（每线程 8x8 标量数组）实测比 v1 慢 7 倍，怀疑 IGC 把 acc[8][8] 放进了私有内存。
这里对比三种写法，只看 bert-fc 这一个形状，选出最快的再回填 kernels.py。
"""
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.cl import CL
from npuforge.cl import kernels as K

rng = np.random.default_rng(1)
cl = CL()
print("CL:", cl.platform_name, "/", cl.device_name)

GEMM_VEC = r"""
#define TS 16
#define TM %(TM)d
#define TN 8
#define BK 16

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

    float4 a0[TM], a1[TM];
    #pragma unroll
    for (int i = 0; i < TM; ++i) { a0[i] = (float4)(0.0f); a1[i] = (float4)(0.0f); }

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
            const float4 b0 = vload4(0, &Bs[k][lx * TN]);
            const float4 b1 = vload4(0, &Bs[k][lx * TN + 4]);
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                a0[i] = fma((float4)(af[i]), b0, a0[i]);
                a1[i] = fma((float4)(af[i]), b1, a1[i]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gr = row0 + ly * TM + i;
        if (gr >= M) continue;
        const int gc = col0 + lx * TN;
        if (gc + 7 < N) {
            vstore4(a0[i], 0, &C[(long)gr * N + gc]);
            vstore4(a1[i], 0, &C[(long)gr * N + gc + 4]);
        } else {
            float tmp[8];
            vstore4(a0[i], 0, tmp);
            vstore4(a1[i], 4, tmp);
            for (int j = 0; j < 8; ++j)
                if (gc + j < N) C[(long)gr * N + gc + j] = tmp[j];
        }
    }
}
"""

M, Nn, Kk = 128, 768, 3072
A = (rng.standard_normal((M, Kk)) * 0.1).astype(np.float32)
B = (rng.standard_normal((Kk, Nn)) * 0.1).astype(np.float32)
ref = A @ B
target_flops = 2.0 * M * Nn * Kk

res = []
for tm in (4, 8):
    src = GEMM_VEC % {"TM": tm}
    try:
        prog = cl.program(src)
    except Exception as e:
        print(f"TM={tm} 编译失败: {str(e)[:200]}")
        continue
    try:
        bbuf = cl.buffer(B)
        cbuf = cl.buffer(nbytes=M * Nn * 4, shape=(M, Nn))
        out = None
        for _ in range(5):
            prog("gemm", [M, Nn, Kk, cl.buffer(A), bbuf, cbuf],
                 (K._round(Nn, 128), K._round(M, 128)), (16, 16))
            cl.finish()
        out = cbuf.read()
        err = float(np.abs(out - ref).max())
        ts = []
        for _ in range(20):
            abuf = cl.buffer(A)
            t0 = time.perf_counter()
            prog("gemm", [M, Nn, Kk, abuf, bbuf, cbuf],
                 (K._round(Nn, 128), K._round(M, 128)), (16, 16))
            cl.finish()
            ts.append((time.perf_counter() - t0) * 1e6)
            abuf.release()
        ts.sort()
        us = ts[len(ts) // 2]
        tf = target_flops / (us * 1e-6) / 1e12
        print(f"  v3 TM={tm} TN=8  {us:8.1f} us  {tf:5.2f} TFLOPS  max_abs={err:.3e}")
        res.append((us, tm))
        bbuf.release()
        cbuf.release()
    except Exception as e:
        print(f"TM={tm} 运行失败: {type(e).__name__} {str(e)[:200]}")

# softmax 局部尺寸
x = (rng.standard_normal((6000, 1500))).astype(np.float32)
e = np.exp(x - x.max(-1, keepdims=True))
sref = e / e.sum(-1, keepdims=True)
for ls in (32, 64, 128):
    try:
        prog = cl.program(K.SOFTMAX_SRC)
        bx = cl.buffer(x)
        by = cl.buffer(nbytes=x.nbytes, shape=x.shape)
        rows = 6000
        glob = ((rows + ls - 1) // ls) * ls
        prog("softmax_rows", [bx, by, rows, 1500], (glob,), (ls,))
        cl.finish()
        out = by.read()
        print(f"  softmax ls={ls} global={glob} err={np.abs(out - sref).max():.3e}")
        bx.release()
        by.release()
    except Exception as ex:
        print(f"  softmax ls={ls} 失败 {type(ex).__name__}: {str(ex)[:120]}")

cl.release()
