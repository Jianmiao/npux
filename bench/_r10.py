import io

KP = "npuforge/cl/kernels.py"
KERNEL = r'''

# S7-16：LayerNormalization（bert/whisper/qwen 共用）。一行一个 work-group，
# 256 线程做 sum / sum_sq 的归约，再按 (x-mean)*rsqrt(var+eps)*gamma+beta 写回。
LN_SRC = r"""
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void layernorm_k(__global const float* __restrict__ x,
                 __global const float* __restrict__ gamma,
                 __global const float* __restrict__ beta,
                 __global float* __restrict__ y,
                 const int D, const float eps)
{
    __local float s1[256];
    __local float s2[256];
    const int r = get_group_id(0);
    const int tid = get_local_id(0);
    const __global float* xr = x + (long)r * D;

    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = xr[i];
        sum += v;
        sq += v * v;
    }
    s1[tid] = sum;
    s2[tid] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            s1[tid] += s1[tid + step];
            s2[tid] += s2[tid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = s1[0] / (float)D;
    const float var = s2[0] / (float)D - mean * mean;
    const float inv = rsqrt(var + eps);
    __global float* yr = y + (long)r * D;
    for (int i = tid; i < D; i += 256)
        yr[i] = (xr[i] - mean) * inv * gamma[i] + beta[i];
}
"""
'''
ks = io.open(KP, encoding="utf-8").read()
if "LN_SRC" not in ks:
    io.open(KP, "a", encoding="utf-8").write(KERNEL)
    print("kernels ok")

p = "npuforge/backends/gpu/cl_dev.py"
s = io.open(p, encoding="utf-8").read()
if "layernorm_k" in s:
    print("already"); raise SystemExit

s = s.replace('_OPS = ("MatMul", "Gemm", "Conv", "Relu", "Clip", "Add", "Mul", "MaxPool",',
              '_OPS = ("MatMul", "Gemm", "Conv", "Relu", "Clip", "Add", "Mul", "LayerNormalization",\n        "MaxPool",')
branch = '''        if t == "LayerNormalization":
            D = int(y.shape[-1])
            rows = int(y.nbytes // 4 // D)
            gn = src[1] if len(src) > 1 else None
            bn = src[2] if len(src) > 2 and src[2] in g.weights else None
            gb_ = w[gn] if gn else None
            bb_ = w[bn] if bn else None
            one = self.cl.buffer(np.ones(D, np.float32)) if gb_ is None else None
            zero = self.cl.buffer(np.zeros(D, np.float32)) if bb_ is None else None
            eps = float(a.get("epsilon", 1e-5))
            self.program(K.LN_SRC)("layernorm_k",
                                   [buf[src[0]], gb_ or one, bb_ or zero, y, D, eps],
                                   (rows * 256,), (256, 1))
            return

'''
s = s.replace('        if t in ("Add", "Mul"):', branch + '        if t in ("Add", "Mul"):', 1)
io.open(p, "w", encoding="utf-8").write(s)
print("dev ok")
