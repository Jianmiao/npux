import io

p = "npuforge/backends/gpu/cl_dev.py"
s = io.open(p, encoding="utf-8").read()
if "GEMM_O_CONV" in s:
    print("already")
    raise SystemExit

s = s.replace("    def _gemm_cfg(self, M, N):", "    def _gemm_cfg(self, M, N, conv=False):")
s = s.replace("""        if not self.gemm_o:
            return K.GEMMH_SRC, "gemm_h", 64, 64, 16""",
"""        if not self.gemm_o or (conv and not self.gemm_o_conv):
            return K.GEMMH_SRC, "gemm_h", 64, 64, 16""")
s = s.replace("src_, kn_, rows_, cols_, lsz = self._gemm_cfg(M, Cout)",
              "src_, kn_, rows_, cols_, lsz = self._gemm_cfg(M, Cout, conv=True)")
s = s.replace("        self.gemm_o = type(self).GEMM_O",
              "        self.gemm_o = type(self).GEMM_O\n        self.gemm_o_conv = type(self).GEMM_O_CONV")
s = s.replace('    GEMM_O = True   # S7-11：用 outer-product 版 gemm_o 取代 gemm_h',
              '    GEMM_O = True   # S7-11：MatMul/Gemm 用 outer-product 版 gemm_o\n    GEMM_O_CONV = True   # S7-11：Conv 的 im2col GEMM 也走 gemm_o（单独开关，整图实测再定）')
io.open(p, "w", encoding="utf-8").write(s)
print("ok")
