import io

# 1) kernels.py：把 bench 里验证过的 gemm_o 源搬进生产
src_file = io.open("bench/s7_outer_src.py", encoding="utf-8").read()
body = src_file[src_file.index('r"""') + 1:].rstrip()
body = body.replace("@TS@", "16").replace("@TM@", "4").replace("@TN@", "4")

kp = "npuforge/cl/kernels.py"
ks = io.open(kp, encoding="utf-8").read()
if "GEMMO_SRC" in ks:
    print("kernels already")
else:
    ks += (
        "\n\n# S7-11：outer-product 寄存器分块 GEMM。\n"
        "# 相比 GEMMH_SRC：local 存 float（转换只在载入做一次）、累加器 TM×TN、\n"
        "# load:FMA 从 1:2 提到 1:4；同时修掉旧内核 `__local half4 Bs[BK/4][COLS/4]`\n"
        "# 少了 4 倍声明、靠局部内存布局侥幸正确的越界问题（TN=8 时直接算错 cos 0.707）。\n"
        "# 同轮 A/B（bench/s7_gemm_ab2.py）：7x7 卷积 1.08x、14x14 1.16x、FFN 1.48x、512x3072 4.37x。\n"
        "GEMMO_SRC = " + body + "\n\n"
        "GEMMO_TM4_SRC = GEMMO_SRC                                  # tile 64x64，小 M 用\n"
        'GEMMO_TM8_SRC = GEMMO_SRC.replace("#define TM 4", "#define TM 8")   # tile 128x64\n'
    )
    io.open(kp, "w", encoding="utf-8").write(ks)
    print("kernels ok")

# 2) cl_dev.py：切到 gemm_o
p = "npuforge/backends/gpu/cl_dev.py"
s = io.open(p, encoding="utf-8").read()
if "GEMMO_TM4_SRC" in s:
    print("dev already")
    raise SystemExit

old_cfg_start = "    def _gemm_cfg(self, M, N):"
i = s.index(old_cfg_start)
j = s.index("    def _conv_bufs_h(", i)
new_cfg = '''    def _gemm_cfg(self, M, N):
        """fp16 GEMM 档位。返回 (源, kernel 名, tile 行, tile 列, local size)。

        gemm_o 是 outer-product 重写（S7-11），同轮 A/B 对 GEMMH 基线全面更快；
        M<=64 时行 tile 用 64（128 行会让一半线程空转）。
        `GEMM_O=False` 可整体回滚到旧 kernel。
        """
        if not self.gemm_o:
            return K.GEMMH_SRC, "gemm_h", 64, 64, 16
        if M <= 64:
            return K.GEMMO_TM4_SRC, "gemm_o", 64, 64, 16
        return K.GEMMO_TM8_SRC, "gemm_o", 128, 64, 16

'''
s = s[:i] + new_cfg + s[j:]

s = s.replace("src_, rows_, cols_, lsz = self._gemm_cfg(",
              "src_, kn_, rows_, cols_, lsz = self._gemm_cfg(")
s = s.replace('self.program(src_)(\n                        "gemm_h",',
              'self.program(src_)(\n                        kn_,')
s = s.replace('pg("gemm_h",', 'pg(kn_,')
s = s.replace("        self.gemm_tune = type(self).GEMM_TUNE",
              "        self.gemm_tune = type(self).GEMM_TUNE\n        self.gemm_o = type(self).GEMM_O")
s = s.replace("    GEMM_TUNE = False",
              "    GEMM_TUNE = False\n    GEMM_O = True   # S7-11：用 outer-product 版 gemm_o 取代 gemm_h")
io.open(p, "w", encoding="utf-8").write(s)
print("dev ok")
