"""分解 fast_repack_constio 里各参数/各布局类型的耗时。"""
from __future__ import annotations
import os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))
import numpy as np
from safetensors import safe_open
from npux.diffusion.layout import SegMap
from npux.diffusion.raw_translate import param_to_ckpt_key, _tensor_to_np
from npux.diffusion.tpl_runtime import TemplateUNetRuntime

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
TPL_DIR = ROOT / "artifacts" / "blobs" / "136x240_tpl"
LAY_DIR = ROOT / "artifacts" / "layout"
CACHE_DIR = ROOT / "artifacts" / "blobs" / "136x240_tpl_lora08_T"

rt = TemplateUNetRuntime(CKPT, str(TPL_DIR), str(LAY_DIR), (136, 240), loras=[], transpose=True, cache_dir=str(CACHE_DIR))
all_names = [p.stem for p in sorted(CACHE_DIR.glob("*.blob"))]
rt.load(skip_names=all_names, post_load=None)
segs = {s[0]: s for s in rt.segs}
names = sys.argv[1:] or ["in7_tr", "mid", "out2"]
for segname in names:
    sg = segs[segname]
    sm = SegMap.from_json(os.path.join(rt.lay_dir, "%s_segmap_%dx%d.json" % (segname, rt.H, rt.W)))
    tpl = open(os.path.join(rt.tpl_dir, segname + ".blob"), "rb").read()
    from npux.diffusion.constio import get_section
    ci0 = get_section(tpl, ".data.ConstIO")
    buf = bytearray(ci0)
    arr = np.frombuffer(buf, dtype="<f2")
    kinds = defaultdict(lambda: [0, 0.0, 0.0, 0])
    print("=== %s entries=%d ===" % (segname, len(sm.items)), flush=True)
    rows = []
    with safe_open(rt.ckpt, framework="pt") as f:
        for name, e in sm.items.items():
            key = param_to_ckpt_key(sg, name)
            t0 = time.perf_counter()
            w = _tensor_to_np(f.get_tensor(key), rt.transpose)
            t1 = time.perf_counter()
            if e.kind in ("bias", "phasevec"):
                e.pack(buf, w)
            else:
                e.pack(arr, w)
            t2 = time.perf_counter()
            k = e.kind
            kinds[k][0] += 1; kinds[k][1] += t1-t0; kinds[k][2] += t2-t1; kinds[k][3] += w.nbytes
            rows.append((t2-t0, t1-t0, t2-t1, e.kind, name, key, tuple(w.shape), w.nbytes))
    print("kind       n   get   pack  weightMB")
    for k, (n, a, b, nb) in sorted(kinds.items(), key=lambda kv: -(kv[1][1]+kv[1][2])):
        print("%-10s %3d %6.2f %6.2f %8.1f" % (k, n, a, b, nb/1e6), flush=True)
    print("-- top entries --")
    for dt, a, b, k, name, key, shape, nb in sorted(rows, reverse=True)[:12]:
        print("%5.2f (get%5.2f pack%5.2f) %-8s %-32s %-28s %s %.1fMB" % (dt, a, b, k, name, key[:28], shape, nb/1e6), flush=True)