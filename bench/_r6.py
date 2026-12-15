import io

# kernels.py：加一个按 (tm,tn) 取源的缓存助手
kp = "npuforge/cl/kernels.py"
ks = io.open(kp, encoding="utf-8").read()
if "def gemm_sk_src" not in ks:
    ks += '''

_GEMM_SK_CACHE = {}


def gemm_sk_src(tm=4, tn=4):
    """按 tile 形状取 gemm_sk 源（同一 (tm,tn) 只替换一次）。

    load:FMA 由 TM/TN 决定：4/4 是 1:2，4/8 是 1:2.67，8/8 是 1:4。
    TN 加宽同时把 A 的重复读次数按比例减少（列 tile 数 = Cout / (16*TN)）。
    """
    key = (tm, tn)
    if key not in _GEMM_SK_CACHE:
        _GEMM_SK_CACHE[key] = (GEMMO_SK_SRC.replace("@TM@", str(tm))
                               .replace("#define TN 4", "#define TN %d" % tn))
    return _GEMM_SK_CACHE[key]
'''
    io.open(kp, "w", encoding="utf-8").write(ks)
    print("kernels ok")

# cl_dev.py：tile 由规则决定，可整体覆盖
p = "npuforge/backends/gpu/cl_dev.py"
s = io.open(p, encoding="utf-8").read()
if "CONV_TN8_MIN_COUT" in s:
    print("already")
    raise SystemExit

s = s.replace("""        rows, cols = (64, 64) if M <= 64 else (128, 64)
        groups = ((Cout + cols - 1) // cols) * ((M + rows - 1) // rows)""",
"""        tm_, tn_ = self._conv_tile(Cout)
        rows, cols = 16 * tm_, 16 * tn_
        groups = ((Cout + cols - 1) // cols) * ((M + rows - 1) // rows)""")

s = s.replace("""                rows_, cols_ = (64, 64) if M <= 64 else (128, 64)
                gx = ((Cout + cols_ - 1) // cols_) * 16
                gy = ((M + rows_ - 1) // rows_) * 16
                tg = ws if ksplit > 1 else gbuf
                src_sk = K.GEMMO_SK_TM4_SRC if M <= 64 else K.GEMMO_SK_TM8_SRC""",
"""                tm_, tn_ = self._conv_tile(Cout)
                rows_, cols_ = 16 * tm_, 16 * tn_
                gx = ((Cout + cols_ - 1) // cols_) * 16
                gy = ((M + rows_ - 1) // rows_) * 16
                tg = ws if ksplit > 1 else gbuf
                src_sk = K.gemm_sk_src(tm_, tn_)""")

helper = '''    def _conv_tile(self, Cout):
        """卷积 GEMM 的 tile 形状。S7-13：Cout>=256 时列 tile 加宽到 128。

        TN=8 让 load:FMA 从 1:2 升到 1:2.67，同时 Cout 方向的列 tile 数减半，
        A 的重复读也随之减半；Cout 小的层（56x56 的 64/128）加宽会有一半线程空转，
        所以只在 Cout>=CONV_TN8_MIN_COUT 时用。
        """
        tn = 8 if (self.conv_tn8 and Cout >= self.conv_tn8_min) else 4
        return 4, tn

'''
s = s.replace("    def _conv_bufs_h(self, name, wname,", helper + "    def _conv_bufs_h(self, name, wname,")
s = s.replace("        self.conv_sk = type(self).CONV_SK",
              "        self.conv_sk = type(self).CONV_SK\n        self.conv_tn8 = type(self).CONV_TN8\n        self.conv_tn8_min = type(self).CONV_TN8_MIN_COUT")
s = s.replace("    CONV_SK = True",
              "    CONV_TN8 = True          # S7-13：Cout 大的层列 tile 加宽\n    CONV_TN8_MIN_COUT = 256\n    CONV_SK = True")
io.open(p, "w", encoding="utf-8").write(s)
print("dev ok")
