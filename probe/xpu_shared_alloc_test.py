import os, sys, ctypes, time
import torch
from torch.xpu.memory import XPUPluggableAllocator
DLL = r"E:\Intel NPU推理后端自建\artifacts\probe\xpu_npu_alloc.dll"
LOG = r"E:\Intel NPU推理后端自建\artifacts\layout\_xpu_npu_alloc.log"
try: os.remove(LOG)
except FileNotFoundError: pass
print("torch", torch.__version__, flush=True)
dll = ctypes.CDLL(DLL)
dll.npu_alloc.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
dll.npu_alloc.restype = ctypes.c_void_p
dll.npu_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
p0 = dll.npu_alloc(256, 0, None)
print("warm npu_alloc ->", hex(p0) if p0 else None, flush=True)
if p0: dll.npu_free(p0, 256, 0, None)
alloc = XPUPluggableAllocator(DLL, "npu_alloc", "npu_free")
print("loaded allocator", flush=True)
torch.xpu.change_current_allocator(alloc)
print("changed allocator", flush=True)
x = torch.arange(1024, dtype=torch.float32, device="xpu") + 1.0
torch.xpu.synchronize()
print("ptr", hex(x.data_ptr()), flush=True)
y = (x * 2.0).cpu()
print("y[:5]", y[:5].tolist(), "ok", bool(torch.equal(y, torch.arange(1024, dtype=torch.float32) * 2 + 2)), flush=True)
p = x.data_ptr()
arr = (ctypes.c_float * 1024).from_address(p)
print("cpu read x[0..3]", [arr[i] for i in range(4)], flush=True)
arr[0] = 12345.0
z = (x + 1.0).cpu()
print("after cpu write x[0], xpu sees", z[0].item(), "expected 12346", flush=True)
print("PASS", flush=True)