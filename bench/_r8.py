import io

# ---------- kernels.py：im2col_h 支持 kpad ----------
kp = "npuforge/cl/kernels.py"
ks = io.open(kp, encoding="utf-8").read()
old_hdr = """                       const int OH, const int OW, const int ksz, const int total)
{
    const int i = get_global_id(0);
    if (i >= total) return;
    const int kk = i % ksz;
    const int row = i / ksz;"""
new_hdr = """                       const int OH, const int OW, const int ksz,
                       const int kpad, const int total)
{
    const int i = get_global_id(0);
    if (i >= total) return;
    // S7-14：kpad 是 4 的倍数（ksz=147 补成 148），多出来的列写 0，
    // 权重侧同样补 0，于是 half4 向量载入成立、conv1 也能走 fp16 路径。
    const int kk = i % kpad;
    const int row = i / kpad;"""
assert old_hdr in ks
ks = ks.replace(old_hdr, new_hdr, 1)
ks = ks.replace("""    half v = (half)0;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W)
        v = (half)x[((long)n * C + c) * H * W + iy * W + ix];
    col[i] = v;""",
"""    half v = (half)0;
    if (kk < ksz && iy >= 0 && iy < H && ix >= 0 && ix < W)
        v = (half)x[((long)n * C + c) * H * W + iy * W + ix];
    col[i] = v;""", 1)
io.open(kp, "w", encoding="utf-8").write(ks)
print("kernels ok")

# ---------- cl_dev.py ----------
p = "npuforge/backends/gpu/cl_dev.py"
s = io.open(p, encoding="utf-8").read()
if "kpad" in s:
    print("already"); raise SystemExit

i = s.index("    def _conv_bufs_h(self, name, wname,")
j = s.index("    # ---------- Conv epilogue 融合 ----------", i)
new_fn = '''    def _conv_bufs_h(self, name, wname, N, Cin, H, W, Cout, KH, KW, OH, OW, ksz):
        """fp16 版 Conv workspace：col 与权重都是 half，GEMM 输出/partial 仍 float。

        S7-14：ksz 不是 4 的倍数时（conv1 的 3x7x7=147）补零到 4 的倍数。half4 载入
        要求 8B 对齐，147 这种行宽会让列矩阵从第二行起整体错位；补到 148 后行宽对齐，
        多出来的一列权重是 0，不影响结果，conv1 也就能吃上 fp16 路径。
        """
        if name in self._conv_h:
            return self._conv_h[name]
        M = N * OH * OW
        kpad = (ksz + 3) // 4 * 4
        colb = self.cl.buffer(nbytes=M * kpad * 2, shape=(M, kpad))
        arr = np.asarray(self.graph.weights[wname], np.float32)
        wm = np.zeros((Cout, kpad), np.float16)
        wm[:, :ksz] = arr.reshape(Cout, ksz).astype(np.float16)
        wtb = self.cl.buffer(np.ascontiguousarray(wm.T))
        gbuf = self.cl.buffer(nbytes=M * Cout * 4, shape=(M, Cout))
        # S7-12：按 occupancy 定 split 数（实测 bench/s7_conv_ksplit_z.json）。
        tm_, tn_ = self._conv_tile(Cout)
        rows, cols = 16 * tm_, 16 * tn_
        groups = ((Cout + cols - 1) // cols) * ((M + rows - 1) // rows)
        if not self.conv_sk or kpad < 32 * 16:
            ksplit = 1
        else:
            ksplit = 8 if groups <= 16 else (2 if groups <= 32 else 1)
            ksplit = max(1, min(ksplit * self.conv_sk_boost, 16, kpad // (2 * 16)))
        ws = (self.cl.buffer(nbytes=ksplit * M * Cout * 4, shape=(ksplit, M, Cout))
              if ksplit > 1 else None)
        self._conv_h[name] = (colb, wtb, gbuf, ws, ksplit, kpad)
        return self._conv_h[name]

'''
s = s[:i] + new_fn + s[j:]

# 条件放开 + 传 kpad
s = s.replace("""            if (ksz >= self.fp16_conv_min and group == 1 and self.fp16_conv
                    and ksz % 4 == 0):
                colb, wtb, gbuf, ws, ksplit = self._conv_bufs_h(""",
"""            if ksz >= self.fp16_conv_min and group == 1 and self.fp16_conv:
                colb, wtb, gbuf, ws, ksplit, kpad = self._conv_bufs_h(""")
s = s.replace("""                ph("im2col_h", [buf[src[0]], colb, Cin, H, W, KH, KW, stride, pads[0],
                                OH, OW, ksz, M * ksz],
                   (K._round(M * ksz, 256),), (256,))""",
"""                ph("im2col_h", [buf[src[0]], colb, Cin, H, W, KH, KW, stride, pads[0],
                                OH, OW, ksz, kpad, M * kpad],
                   (K._round(M * kpad, 256),), (256,))""")
s = s.replace('self.program(src_sk)("gemm_sk", [M, Cout, ksz, ksplit, colb, wtb, tg],',
              'self.program(src_sk)("gemm_sk", [M, Cout, kpad, ksplit, colb, wtb, tg],')
io.open(p, "w", encoding="utf-8").write(s)
print("dev ok")
