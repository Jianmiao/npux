from __future__ import annotations
import os, sys, time, collections, gc
import numpy as np, torch
from safetensors import safe_open
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")
from npux.diffusion import seg_compile as SC
from npux.diffusion.constio import get_section
from npux.diffusion.layout import SegMap
from bench import learn_seg as LS

seg = sys.argv[1] if len(sys.argv) > 1 else "out2"
lay = os.path.join(ROOT, "artifacts", "layout")
td = os.path.join(ROOT, "artifacts", "blobs", "136x240_tpl_lora08_T")
sm = SegMap.from_json(os.path.join(lay, "%s_segmap_136x240.json" % seg))
tpl = open(os.path.join(td, seg + ".blob"), "rb").read()
ci0 = get_section(tpl, ".data.ConstIO")
with safe_open(LS.CKPT, framework="pt") as f:
    sg = next(s for s in SC.scan(f) if s[0] == seg)
    mod, _ = SC.build(f, sg, None, torch.float16)
    P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
del mod; gc.collect()
ci = bytearray(ci0); view = memoryview(ci); arr = np.frombuffer(view, "<f2")
bykind = collections.defaultdict(float); cnt = collections.Counter()
for name, e in sm.items.items():
    t0 = time.perf_counter()
    w = P[name]
    if e.kind in ("bias", "phasevec"):
        e.pack(view, w)
    else:
        e.pack(arr, w)
    dt = time.perf_counter() - t0
    bykind[e.kind] += dt; cnt[e.kind] += 1
print(seg, "total %.3fs" % sum(bykind.values()))
for k, v in sorted(bykind.items(), key=lambda kv: -kv[1]):
    print("  %-10s n=%3d %.3fs (%.1f%%)" % (k, cnt[k], v, 100*v/sum(bykind.values())))
# top 10 single params
items = []
ci = bytearray(ci0); view = memoryview(ci); arr = np.frombuffer(view, "<f2")
for name, e in sm.items.items():
    t0 = time.perf_counter(); w = P[name]
    if e.kind in ("bias", "phasevec"): e.pack(view, w)
    else: e.pack(arr, w)
    items.append((time.perf_counter()-t0, name, e.kind, w.shape))
for dt, name, kind, shp in sorted(items, reverse=True)[:12]:
    print("  top %.3fs %-12s %-8s %s" % (dt, name, kind, shp))