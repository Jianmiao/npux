import io

# ---------- kernels.py ----------
bench = io.open("bench/s7_conv_ksplit_z.py", encoding="utf-8").read()
i = bench.index('SK_SRC = r"""')
j = bench.index('"""\n', i + 12)
body = bench[i:j + 3].split("=", 1)[1].strip()

kp = "npuforge/cl/kernels.py"
ks = io.open(kp, encoding="utf-8").read()
if "GEMMO_SK_SRC" not in ks:
    ks += (
        "\n\n# S7-12：把 split-K 挂到 grid.z 的 GEMM。多个 launch 的 split-K 会被 21us/次\n"
        "# 的启动开销吃掉（16 split = 336us），这里一个 kernel 里铺开 ksplit 倍工作组，\n"
        "# 各自算一段 K 写自己的 plane，再由 reduce_n 求和。\n"
        "GEMMO_SK_SRC = " + body + "\n\n"
        "GEMMO_SK_TM4_SRC = GEMMO_SK_SRC\n"
        'GEMMO_SK_TM8_SRC = GEMMO_SK_SRC.replace("#define TM 4", "#define TM 8")\n'
    )
    io.open(kp, "w", encoding="utf-8").write(ks)
    print("kernels ok")

# ---------- cl_dev.py ----------
p = "npuforge/backends/gpu/cl_dev.py"
s = io.open(p, encoding="utf-8").read()
if "gemm_sk" in s:
    print("dev already")
    raise SystemExit

# 1) ksplit 按 occupancy 定
old = """        ksplit = 4 if M <= 256 else 1"""
new = """        # S7-12：按 occupancy 定 split 数（实测 bench/s7_conv_ksplit_z.json）。
        # groups<=16（7x7 / 14x14 层）铺 8 份，<=32（28x28）铺 2 份，其余不拆。
        rows, cols = (64, 64) if M <= 64 else (128, 64)
        groups = ((Cout + cols - 1) // cols) * ((M + rows - 1) // rows)
        if not self.conv_sk or ksz < 32 * 16:
            ksplit = 1
        else:
            ksplit = 8 if groups <= 16 else (2 if groups <= 32 else 1)
            ksplit = max(1, min(ksplit, ksz // (2 * 16)))"""
assert old in s
s = s.replace(old, new, 1)

# 2) conv 的 GEMM 换成单次 launch 的 gemm_sk
i0 = s.index("                src_, kn_, rows_, cols_, lsz = self._gemm_cfg(M, Cout, conv=True)")
i1 = s.index("                tot2 = N * Cout * OH * OW", i0)
new_block = '''                rows_, cols_ = (64, 64) if M <= 64 else (128, 64)
                gx = ((Cout + cols_ - 1) // cols_) * 16
                gy = ((M + rows_ - 1) // rows_) * 16
                tg = ws if ksplit > 1 else gbuf
                src_sk = K.GEMMO_SK_TM4_SRC if M <= 64 else K.GEMMO_SK_TM8_SRC
                self.program(src_sk)("gemm_sk", [M, Cout, ksz, ksplit, colb, wtb, tg],
                                     (gx, gy, ksplit), (16, 16, 1))
                if ksplit > 1:
                    self.program(K.GEMM2_SRC)(
                        "reduce_n", [ws, gbuf, M * Cout, ksplit],
                        (K._round(M * Cout, 256),), (256,))
'''
s = s[:i0] + new_block + s[i1:]

s = s.replace("        self.gemm_o_conv = type(self).GEMM_O_CONV",
              "        self.gemm_o_conv = type(self).GEMM_O_CONV\n        self.conv_sk = type(self).CONV_SK")
s = s.replace("    GEMM_O_CONV = False",
              "    GEMM_O_CONV = False\n    CONV_SK = True   # S7-12：卷积 GEMM 的 split-K 挂 grid.z（按 occupancy 选份数）")
io.open(p, "w", encoding="utf-8").write(s)
print("dev ok")
