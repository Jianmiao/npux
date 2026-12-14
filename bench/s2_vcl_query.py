"""VCL 侧的能力探测入口：vclGetCompilerSupportedOptions / vclQueryNetwork*。

之前结论「pfnQueryNetwork 不可用」只查了 UMD；实际上 vclQueryNetwork 在
openvino_intel_npu_compiler_loader.dll 的导出表里。这里分步验证，任何一步失败
都单独打印，不让整个脚本崩掉。
"""
import ctypes
import os
import sys

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
from npuforge.vcl import Compiler

c = Compiler()
print("public attrs:", [a for a in dir(c) if not a.startswith("_")])

info = getattr(c, "info", None)
if callable(info):
    try:
        i = info()
        print("CompilerInfo:", i)
        print("options count:", len(getattr(i, "options", [])))
        for o in sorted(getattr(i, "options", []))[:80]:
            print("   ", o)
    except Exception as e:
        print("info() failed:", e)

# 直接试 vclGetCompilerSupportedOptions
try:
    n = ctypes.c_uint64(0)
    st = c._lib.vclGetCompilerSupportedOptions(c._compiler, None, ctypes.byref(n))
    print(f"\nvclGetCompilerSupportedOptions(NULL): st={st} size={n.value}")
    if st == 0 and n.value:
        buf = ctypes.create_string_buffer(n.value + 1)
        st2 = c._lib.vclGetCompilerSupportedOptions(c._compiler, buf, ctypes.byref(n))
        txt = buf.value.decode(errors="replace")
        print(f"  st2={st2} len={len(txt)}")
        print("  head:", txt[:600].replace("\n", " | "))
        opts = [x for x in txt.split() if x.startswith("-")]
        print(f"  option-like tokens: {len(opts)}")
        print("  ", sorted(set(opts))[:60])
except Exception as e:
    print("vclGetCompilerSupportedOptions failed:", e)

# 探测导出是否存在
print("\nvclQueryNetwork* exports:")
for sym in ("vclQueryNetworkCreate", "vclQueryNetwork", "vclQueryNetworkDestroy"):
    try:
        fn = getattr(c._lib, sym)
        print(f"  {sym}: {fn}")
    except AttributeError:
        print(f"  {sym}: MISSING")
