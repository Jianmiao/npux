import io

KERNEL = r'''

# S7-15：首层专用直接卷积（Cin 很小、权重整块塞得进 local）。
#
# conv1 在 im2col 路径上的问题是流量而不是算力：M=12544、K=147，col 矩阵 3.7MB 写 +
# 3.7MB 读，col2im 再读 3.2MB 写 3.2MB，合计 ~17MB，下限 230us 而实测 660us。
# 这里 Cin*KH*KW*Cout = 3*7*7*64 = 9408 个 half 只有 18.8KB，一个 work-group 全量搬进
# local，每个线程算 OCT 个输出通道的同一个像素：147 次全局载入换 147*OCT 次 FMA，
# 权重从 local 用 half4 读，完全不产生 col 矩阵。
CONV_WL_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define OCT 8
#define TPB 256
#define WLEN 9472

__kernel __attribute__((reqd_work_group_size(TPB, 1, 1)))
void conv_wlocal(const int Cin, const int H, const int W, const int Cout,
                 const int KH, const int KW, const int stride, const int pad,
                 const int OH, const int OW,
                 __global const float* __restrict__ x,
                 __global const half* __restrict__ w,
                 __global const float* __restrict__ bias,
                 __global const float* __restrict__ resb,
                 __global float* __restrict__ y,
                 const int do_relu)
{
    __local half wl[WLEN];
    const int tid = get_local_id(0);
    const int ks = Cin * KH * KW;
    const int nw = ks * Cout;
    const int nth = TPB;
    for (int t = tid; t < nw; t += nth) wl[t] = w[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int p = get_global_id(0);
    if (p >= OH * OW) return;
    const int ob = get_group_id(1) * OCT;
    if (ob >= Cout) return;

    const int oh = p / OW;
    const int ow = p - oh * OW;

    float4 a0 = (float4)(0.0f);
    float4 a1 = (float4)(0.0f);
    for (int c = 0; c < Cin; ++c) {
        for (int ky = 0; ky < KH; ++ky) {
            const int iy = oh * stride + ky - pad;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < KW; ++kx) {
                const int ix = ow * stride + kx - pad;
                if (ix < 0 || ix >= W) continue;
                const int k = (c * KH + ky) * KW + kx;
                const float v = x[(c * H + iy) * W + ix];
                const half4 h0 = *((__local const half4*)(wl + k * Cout + ob));
                const half4 h1 = *((__local const half4*)(wl + k * Cout + ob + 4));
                a0 += (float4)(v) * convert_float4(h0);
                a1 += (float4)(v) * convert_float4(h1);
            }
        }
    }

    const int plane = OH * OW;
    float r0[4] = {a0.x, a0.y, a0.z, a0.w};
    float r1[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int oc = ob + j;
        if (oc >= Cout) break;
        float v = (j < 4 ? r0[j] : r1[j - 4]);
        if (bias) v += bias[oc];
        if (resb) v += resb[(long)oc * plane + p];
        if (do_relu) v = v > 0.0f ? v : 0.0f;
        y[(long)oc * plane + p] = v;
    }
}
"""
'''

kp = "npuforge/cl/kernels.py"
ks = io.open(kp, encoding="utf-8").read()
if "CONV_WL_SRC" not in ks:
    io.open(kp, "a", encoding="utf-8").write(KERNEL)
    print("kernels ok")

p = "npuforge/backends/gpu/cl_dev.py"
s = io.open(p, encoding="utf-8").read()
if "conv_wlocal" in s:
    print("already"); raise SystemExit

old = """                M = N * OH * OW
                ph = self.program(K.IM2COLH_SRC)"""
new = '''                M = N * OH * OW
                # S7-15：首层（Cin<=4、权重总量能进 local）直接不建 col 矩阵
                if (N == 1 and Cin <= 4 and Cout <= 128 and self.conv_wlocal
                        and kpad * Cout <= 9472 and Cout % 8 == 0 and stride >= 2):
                    rb0 = buf[res] if res else None
                    self.program(K.CONV_WL_SRC)("conv_wlocal",
                        [Cin, H, W, Cout, KH, KW, stride, pads[0], OH, OW,
                         buf[src[0]], wtb, bb, rb0, y, 1 if relu else 0],
                        (K._round(M, 256), (Cout // 8) * 8), (256, 1))
                    return
                ph = self.program(K.IM2COLH_SRC)'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace("        self.conv_sk = type(self).CONV_SK",
              "        self.conv_wlocal = type(self).CONV_WLOCAL\n        self.conv_sk = type(self).CONV_SK")
s = s.replace("    CONV_SK_BOOST = 1", "    CONV_WLOCAL = True   # S7-15：首层走权重常驻 local 的直接卷积\n    CONV_SK_BOOST = 1")
io.open(p, "w", encoding="utf-8").write(s)
print("dev ok")
