"""拆解单段图加载耗时：zeGraphCreate/发现 / initialize / run / close。"""
from __future__ import annotations
import argparse, gc, os, sys, time
import numpy as np, torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux import zero
from npux.diffusion import seg_compile as SC
from bench import learn_seg as LS

CKPT = LS.CKPT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    a = ap.parse_args()
    td = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl_lora08_T" % (a.h, a.w))
    tp = os.path.join(td, a.seg + ".blob")
    blob = open(tp, "rb").read()
    rt = zero.Runtime()
    t0 = time.perf_counter()
    g = zero.Graph(rt, blob, init=False)
    t1 = time.perf_counter()
    init_stage = g.init_stage
    print("  inputs=%s" % [(arg.name, arg.shape, arg.dtype) for arg in g.inputs], flush=True)
    g.initialize()
    t2 = time.perf_counter()
    feeds = {arg.name: np.zeros(arg.shape, dtype=arg.dtype) for arg in g.inputs}
    t3 = time.perf_counter()
    _ = g.run(feeds)
    t4 = time.perf_counter()
    g.run(feeds)
    t5 = time.perf_counter()
    g.close()
    t6 = time.perf_counter()
    print("%-8s size=%6.1fMB create+discover=%.3fs init(stage=%d)=%.3fs run1=%.3fs run2=%.3fs close=%.3fs"
          % (a.seg, len(blob)/1048576, t1-t0, init_stage, t2-t1, t4-t3, t5-t4, t6-t5), flush=True)
    print("  create_ms=%.2f" % g.load_ms, flush=True)

if __name__ == "__main__":
    main()