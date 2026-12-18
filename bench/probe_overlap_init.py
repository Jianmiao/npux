"""测 NPU 执行当前段时，CPU 线程能不能同时 zeGraphCreate/Initialize 下一段 graph。

对照：
  serial  = run A (同步) + load B
  overlap = 提交 A 的 graph execute（不同步）→ 立刻 load B → 再同步 A
若 overlap 明显小于 serial，说明滚动双缓冲可以把加载藏进计算。
"""
from __future__ import annotations
import os, sys, time, gc
import numpy as np
from pathlib import Path
ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))
from npux import zero

TD = ROOT / "artifacts" / "blobs" / "136x240_tpl_lora08_T"
A = sys.argv[1] if len(sys.argv) > 1 else "out4"
B = sys.argv[2] if len(sys.argv) > 2 else "out2"

def blob(name):
    return open(TD / (name + ".blob"), "rb").read()

def feeds_for(g):
    return {a.name: np.zeros(a.shape, dtype=a.dtype) for a in g.inputs}

def submit_async(g, feeds):
    g._ensure_pipeline()
    by_name = {a.name: a for a in g.inputs}
    for name, data in feeds.items():
        a = by_name[name]; tt = g._tensors[a.index]; tt.array[...] = data
    cl = g._exec_list()
    st = g.rt.zeCommandQueueExecuteCommandLists(g._queue, 1, __import__("ctypes").byref(cl), None)
    if st != 0:
        raise zero.ZeroError("execute", st)

rt = zero.Runtime()
print("segments A=%s B=%s" % (A, B), flush=True)
gA = rt.load(blob(A))
fA = feeds_for(gA)
gA.run(fA)  # warm
t0 = time.perf_counter(); gA.run(fA); t_run = time.perf_counter() - t0
print("A warm run %.3fs" % t_run, flush=True)

t0 = time.perf_counter()
gB = rt.load(blob(B))
t_load_serial = time.perf_counter() - t0
gB.close(); del gB; gc.collect()
print("serial B load %.3fs" % t_load_serial, flush=True)

# overlap
t0 = time.perf_counter()
submit_async(gA, fA)
t_sub = time.perf_counter() - t0
t1 = time.perf_counter()
gB = rt.load(blob(B))
t_load_overlap = time.perf_counter() - t1
t2 = time.perf_counter()
st = rt.zeCommandQueueSynchronize(gA._queue, 10_000_000_000)
t_sync = time.perf_counter() - t2
t_total = time.perf_counter() - t0
print("overlap submit=%.3fs  loadB_during_exec=%.3fs  waitA=%.3fs  total=%.3fs sync_st=%d"
      % (t_sub, t_load_overlap, t_sync, t_total, st), flush=True)

gB.close(); gA.close()
print("serial sum = %.3fs, overlap total = %.3fs" % (t_run + t_load_serial, t_total), flush=True)