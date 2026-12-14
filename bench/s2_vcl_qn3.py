"""最后一击：不设 argtypes，按 3 参数调 vclQueryNetworkCreate。

上次 3 参数报 "takes at least 5 arguments" 是 ctypes 的 argtypes 校验，不是真实签名。
这里把 argtypes 清空，按最常见的 C API 形态试：
    vclQueryNetworkCreate(compiler, const vcl_executable_desc_t* desc, &handle)
"""
import ctypes
import sys
from ctypes import POINTER, byref, c_uint8, c_uint64, c_void_p

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
from pathlib import Path

from npuforge import vcl

ROOT = Path(r"E:\Intel NPU推理后端自建")
c = vcl.Compiler()
L = c._lib

xml = (ROOT / "bench" / "ir" / "s2_resnet18.xml").read_bytes()
wbin = (ROOT / "bench" / "ir" / "s2_resnet18.bin").read_bytes()
payload = c.pack_ir(xml, wbin, c.info.version)
opts = c.build_options([vcl.TensorSpec(0, "f16", 4)], [vcl.TensorSpec(0, "f16", 2)])
arr = (c_uint8 * len(payload)).from_buffer_copy(payload)

desc = vcl._ExecutableDesc()
desc.modelIRData = ctypes.cast(arr, POINTER(c_uint8))
desc.modelIRSize = len(payload)
desc.options = opts
desc.optionsSize = len(opts)

for sym in ("vclQueryNetworkCreate", "vclQueryNetwork", "vclQueryNetworkDestroy"):
    fn = getattr(L, sym)
    fn.restype = ctypes.c_uint32
L.vclQueryNetworkCreate.argtypes = [c_void_p, c_void_p, POINTER(c_void_p)]
L.vclQueryNetwork.argtypes = [c_void_p, ctypes.c_char_p, POINTER(c_uint64)]
L.vclQueryNetworkDestroy.argtypes = [c_void_p]

handle = c_void_p()
print("3-arg: (compiler, &desc, &handle) ...", flush=True)
st = L.vclQueryNetworkCreate(c._compiler, c_void_p(ctypes.addressof(desc)), byref(handle))
print(f"  st={st} handle={handle.value}")
if st != 0:
    print("  log:", c._read_log()[:600])
    sys.exit(1)
if not handle.value:
    print("  handle 空")
    sys.exit(1)

n = c_uint64(0)
st2 = L.vclQueryNetwork(c_void_p(handle.value), None, byref(n))
print(f"vclQueryNetwork(size): st={st2} size={n.value}")
if st2 == 0 and n.value:
    buf = ctypes.create_string_buffer(n.value + 1)
    st3 = L.vclQueryNetwork(c_void_p(handle.value), buf, byref(n))
    txt = buf.value.decode(errors="replace")
    print(f"vclQueryNetwork(data): st={st3} len={len(txt)}")
    print(txt[:1500])
    (ROOT / "bench" / "s2_query_network.txt").write_text(txt, encoding="utf-8")
    print("saved -> bench/s2_query_network.txt")
else:
    print("  log:", c._read_log()[:600])
L.vclQueryNetworkDestroy(c_void_p(handle.value))
print("destroyed")
