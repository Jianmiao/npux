"""把 NPU 编译拆成 4 段计时，定位比 OpenVINO 慢在哪。

OpenVINO 自己在 VCL 之上没有额外开销（它也是调同一个 dll），
所以我们比 OV 慢的部分一定在自己这侧：ONNX 解析 / IR 文本生成 / 权重打包。
"""
import json
import os
import sys
import time

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
import ctypes
from ctypes import POINTER, byref, c_uint8, c_uint64, c_void_p

from npuforge import vcl
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

ROOT = r"E:\Intel NPU推理后端自建"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-0.5b-prefill.onnx"
NAME = os.path.splitext(MODEL)[0]

t0 = time.perf_counter()
g = OnnxFrontend().load(os.path.join(ROOT, "models", MODEL))
t_front = time.perf_counter() - t0

t0 = time.perf_counter()
xml, wbin = export_ir(g, weight_dtype="float32")
t_export = time.perf_counter() - t0

c = vcl.Compiler()
t0 = time.perf_counter()
payload = c.pack_ir(xml, wbin, c.info.version)
opts = c.build_options([vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.inputs)],
                       [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(g.outputs)])
t_pack = time.perf_counter() - t0

arr = (c_uint8 * len(payload)).from_buffer_copy(payload)
desc = vcl._ExecutableDesc()
desc.modelIRData = ctypes.cast(arr, POINTER(c_uint8))
desc.modelIRSize = len(payload)
desc.options = opts
desc.optionsSize = len(opts)

exe = c_void_p()
t0 = time.perf_counter()
st = c._lib.vclExecutableCreate(c._compiler, desc, byref(exe))
t_vcl = time.perf_counter() - t0
assert st == 0, (st, c._read_log()[:400])

size = c_uint64(0)
t0 = time.perf_counter()
c._lib.vclExecutableGetSerializableBlob(exe, None, byref(size))
buf = (c_uint8 * size.value)()
c._lib.vclExecutableGetSerializableBlob(exe, buf, byref(size))
t_blob = time.perf_counter() - t0
c._lib.vclExecutableDestroy(exe)

total = t_front + t_export + t_pack + t_vcl + t_blob
out = {
    "model": MODEL, "nodes": len(g.ops),
    "xml_bytes": len(xml), "weights_bytes": len(wbin), "blob_bytes": int(size.value),
    "ms": {"frontend": round(t_front * 1000, 1), "export_ir": round(t_export * 1000, 1),
           "pack": round(t_pack * 1000, 1), "vcl_compile": round(t_vcl * 1000, 1),
           "get_blob": round(t_blob * 1000, 1), "total": round(total * 1000, 1)},
}
for k in ("frontend", "export_ir", "pack", "vcl_compile", "get_blob"):
    out["ms"][k + "_pct"] = round(out["ms"][k] / (total * 1000) * 100, 1)
print(json.dumps(out, indent=2, ensure_ascii=False))

p = os.path.join(ROOT, "bench", "s2_compile_profile.json")
old = {}
if os.path.exists(p):
    old = json.load(open(p, encoding="utf-8"))
old[NAME] = out
json.dump(old, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved ->", p)
