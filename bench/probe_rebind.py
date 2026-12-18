"""探测：已初始化的动态图能否 zeGraphSetArgumentValue 重绑权重指针（复用同拓扑图省内存）。"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")
import numpy as np
from ctypes import c_void_p
import psutil
from npux.diffusion.dyn_runtime import DynamicUNetRuntime

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
INDEX = os.path.join(ROOT, "artifacts", "blobs", "136x240_dyn", "index.json")
proc = psutil.Process()

rt = DynamicUNetRuntime(CKPT, INDEX, loras=None, log=lambda *x: print(*x, flush=True))
print("init rss=%.0fMB" % (proc.memory_info().rss / 1048576), flush=True)
segs = {s["name"]: s for s in rt.index["segments"]}
g4, g5 = rt.nets["in4_tr"], rt.nets["in5_tr"]
rng = np.random.RandomState(0)
x = (rng.randn(1, 640, 68, 120).astype(np.float32) * 0.1)
ctx = (rng.randn(1, 77, 2048).astype(np.float32) * 0.1)


def out(g):
    return next(iter(g.run({"x": x, "ctx": ctx}).values())).copy()


a = out(g4); b = out(g5)
print("before rebind: out4 vs out5 maxdiff=%.6g cos=%.6f" % (
    np.abs(a - b).max(),
    float(np.dot(a.ravel().astype(np.float64), b.ravel().astype(np.float64)) /
          (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))), flush=True)

# 把 g4 的每个权重参数重绑到 in5_tr 在池中的偏移
w4 = {w["name"]: w for w in segs["in4_tr"]["weights"]}
w5 = {w["name"]: w for w in segs["in5_tr"]["weights"]}
arg_by_name = {a.name: a for a in g4.inputs}
bad = 0
for nm, w in w5.items():
    ai = arg_by_name.get(nm)
    if ai is None:
        print("missing arg", nm); bad += 1; continue
    ptr = c_void_p(rt.pool_ptr + int(w["offset"]))
    st = rt.rt._setarg(g4.handle, ai.index, ptr)
    if st != 0:
        print("setarg fail", nm, hex(st)); bad += 1
print("rebind errors:", bad, flush=True)
c = out(g4)
print("after rebind: g4 vs out5 maxdiff=%.6g cos=%.6f; g4 vs old g4 maxdiff=%.6g" % (
    np.abs(c - b).max(),
    float(np.dot(c.ravel().astype(np.float64), b.ravel().astype(np.float64)) /
          (np.linalg.norm(c) * np.linalg.norm(b) + 1e-30)),
    np.abs(c - a).max()), flush=True)

# 测量关图/重新建图耗时与内存
m0 = proc.memory_info().rss
t0 = time.perf_counter(); g5.close(); t1 = time.perf_counter()
m1 = proc.memory_info().rss
seg5 = segs["in5_tr"]
bind5 = {w["name"]: rt.pool_ptr + int(w["offset"]) for w in seg5["weights"]}
p5 = os.path.join(os.path.dirname(INDEX), seg5["blob"])
g5b = rt.rt.load_file(p5, bindings=bind5); t2 = time.perf_counter()
m2 = proc.memory_info().rss
print("in5_tr close %.2fs rss %.0f->%.0fMB; reload %.2fs rss->%.0fMB" % (
    t1 - t0, m0/1048576, m1/1048576, t2 - t1, m2/1048576), flush=True)
d = out(g5b)
print("reloaded g5 vs b maxdiff=%.6g" % np.abs(d - b).max(), flush=True)
rt.close()