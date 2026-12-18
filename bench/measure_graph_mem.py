from __future__ import annotations
import gc, os, sys, time
from pathlib import Path
import psutil
ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))
from npux import zero

def mem():
    p = psutil.Process()
    mi = p.memory_info()
    return mi.rss / 1048576, mi.private / 1048576

def load_one(rt, td, name):
    blob = open(td / (name + ".blob"), "rb").read()
    t0 = time.perf_counter()
    g = rt.load(blob)
    t1 = time.perf_counter()
    feeds = {a.name: __import__("numpy").zeros(a.shape, dtype=a.dtype) for a in g.inputs}
    g.run(feeds)
    t2 = time.perf_counter()
    g._blob_buf = None
    gc.collect()
    return g, t1 - t0, t2 - t1

rt = zero.Runtime()
gc.collect()
print("baseline RSS=%.0f private=%.0f MB" % mem(), flush=True)
td = ROOT / "artifacts" / "blobs" / "136x240_tpl_lora08_T"
segs = sys.argv[1:] or ["conv_in", "out", "in1_res", "in2_res", "out6", "out7", "out8"]
graph = []
for nm in segs:
    g, dt_l, dt_r = load_one(rt, td, nm)
    graph.append(g)
    print("after %-8s load=%.2fs run=%.2fs RSS=%.0f private=%.0f MB" % ((nm, dt_l, dt_r) + mem()), flush=True)
print("closing...", flush=True)
for g in graph:
    g.close()
gc.collect()
print("after close RSS=%.0f private=%.0f MB" % mem(), flush=True)
rt.close() if hasattr(rt, "close") else None