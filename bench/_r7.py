import io

p = "npuforge/backends/gpu/cl_dev.py"
s = io.open(p, encoding="utf-8").read()
if "CONV_SK_BOOST" in s:
    print("already"); raise SystemExit
s = s.replace("""            ksplit = 8 if groups <= 16 else (2 if groups <= 32 else 1)
            ksplit = max(1, min(ksplit, ksz // (2 * 16)))""",
"""            ksplit = 8 if groups <= 16 else (2 if groups <= 32 else 1)
            ksplit = max(1, min(ksplit * self.conv_sk_boost, 16, ksz // (2 * 16)))""")
s = s.replace("        self.conv_tn8 = type(self).CONV_TN8",
              "        self.conv_sk_boost = type(self).CONV_SK_BOOST\n        self.conv_tn8 = type(self).CONV_TN8")
s = s.replace("    CONV_TN8 = False", "    CONV_SK_BOOST = 1   # S7-13：split 份数倍率（experiment 用）\n    CONV_TN8 = False")
io.open(p, "w", encoding="utf-8").write(s)
print("ok")
