"""诊断 DynamicUNetRuntime 加载期内存峰值来源。"""
import gc, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")
import numpy as np, psutil, torch
from safetensors import safe_open
from npux import zero
from npux.diffusion import seg_compile as SC
import ctypes
from ctypes import wintypes

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
INDEX = os.path.join(ROOT, "artifacts", "blobs", "136x240_dyn", "index.json")
proc = psutil.Process()

class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

def mem(tag):
    pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    mi = proc.memory_info()
    print(f"{tag:<16} rss={mi.rss/1048576:7.0f}MB private={pmc.PagefileUsage/1048576:7.0f}MB peak_ws={pmc.PeakWorkingSetSize/1048576:7.0f}MB", flush=True)

mem("start")
rt = zero.Runtime(); mem("zero.Runtime")
idx = json.load(open(INDEX, encoding="utf-8"))
pool = zero.Tensor(rt, (int(idx["total_bytes"]),), np.uint8)
mem("pool alloc")
with safe_open(CKPT, framework="pt") as f:
    scanned = SC.scan(f); scan = {s[0]: s for s in scanned}
    mem("safe_open+scan")
    for seg in idx["segments"]:
        sg = scan[seg["name"]]
        t0 = time.perf_counter()
        mod, _ = SC.build(f, sg, None, torch.float16)
        P = {k: v.detach().cpu().numpy() for k, v in mod.named_parameters()}
        t1 = time.perf_counter()
        for w in seg["weights"]:
            arr = P[w["name"]]
            if arr.dtype != np.float16: arr = arr.astype(np.float16)
            if arr.ndim == 4 and tuple(arr.shape[2:]) == (3, 3):
                arr = np.ascontiguousarray(arr.transpose(0, 1, 3, 2))
            off = int(w["offset"]); n = int(w["nbytes"])
            pool.array[off:off+n].view(np.float16).reshape(w["shape"])[...] = arr
        t2 = time.perf_counter()
        del mod, P; gc.collect()
        mem(f"{seg['name']}")
mem("fill done")
for seg in idx["segments"]:
    bindings = {w["name"]: pool.ptr.value + int(w["offset"]) for w in seg["weights"]}
    path = os.path.join(os.path.dirname(INDEX), seg["blob"])
    g = rt.load_file(path, bindings=bindings)
    mem(f"graph {seg['name']}")