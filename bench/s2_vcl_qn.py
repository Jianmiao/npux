"""试调 VCL 的 QueryNetwork：拿「某层在某平台上是否支持」的权威答案。

vcl_interface.h 的签名有多种版本，这里按最可能的一种试：
  vclQueryNetworkCreate(compiler, modelIR, modelIRSize, desc, &handle)
  vclQueryNetwork(handle, result, &resultSize)   // 两阶段：先要长度再取内容
  vclQueryNetworkDestroy(handle)

任何一步返回非 0 都直接打印返回码与 VCL 日志，不猜下一步。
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
print(f"IR {len(xml)} B, weights {len(wbin)} B, compiler {c.info.version}")

payload = c.pack_ir(xml, wbin, c.info.version)
opts = c.build_options([vcl.TensorSpec(0, "f16", 4)], [vcl.TensorSpec(0, "f16", 2)])
arr = (c_uint8 * len(payload)).from_buffer_copy(payload)

desc = vcl._ExecutableDesc()
desc.modelIRData = ctypes.cast(arr, POINTER(c_uint8))
desc.modelIRSize = len(payload)
desc.options = opts
desc.optionsSize = len(opts)

L.vclQueryNetworkCreate.argtypes = [c_void_p, POINTER(vcl._ExecutableDesc), c_void_p,
                                    c_uint64, POINTER(c_void_p)]
L.vclQueryNetworkCreate.restype = ctypes.c_uint32
L.vclQueryNetwork.argtypes = [c_void_p, ctypes.c_char_p, POINTER(c_uint64)]
L.vclQueryNetwork.restype = ctypes.c_uint32
L.vclQueryNetworkDestroy.argtypes = [c_void_p]
L.vclQueryNetworkDestroy.restype = ctypes.c_uint32

handle = c_void_p()
xml_ptr = ctypes.cast((c_uint8 * len(xml)).from_buffer_copy(xml), c_void_p)
print("calling vclQueryNetworkCreate(compiler, &desc, modelIR, size, &handle) ...", flush=True)
st = L.vclQueryNetworkCreate(c._compiler, byref(desc), xml_ptr, len(xml), byref(handle))
print(f"  st={st} handle={handle.value}")
if st != 0:
    print("  log:", c._read_log()[:800])
    sys.exit(1)
if not handle.value:
    print("  handle 为空，签名可能对但语义不同")
    sys.exit(1)

n = c_uint64(0)
st2 = L.vclQueryNetwork(handle, None, byref(n))
print(f"vclQueryNetwork(size): st={st2} size={n.value}")
if st2 == 0 and n.value:
    buf = ctypes.create_string_buffer(n.value + 1)
    st3 = L.vclQueryNetwork(handle, buf, byref(n))
    txt = buf.value.decode(errors="replace")
    print(f"vclQueryNetwork(data): st={st3} len={len(txt)}")
    print("---- head ----")
    print(txt[:1200])
    print("---- tail ----")
    print(txt[-400:])
    (ROOT / "bench" / "s2_query_network.txt").write_text(txt, encoding="utf-8")
    print("saved -> bench/s2_query_network.txt")
else:
    print("  log:", c._read_log()[:800])

L.vclQueryNetworkDestroy(handle)
print("destroyed")
