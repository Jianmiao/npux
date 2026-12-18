"""测一段从原始 checkpoint 读权重并重打成 ConstIO 的耗时（流式翻译成本基线）。"""
from __future__ import annotations
import argparse, gc, os, sys, time
import numpy as np, torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC
from npux.diffusion.constio import get_section
from npux.diffusion.layout import SegMap
from bench import learn_seg as LS

CKPT = LS.CKPT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="in1_res")
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--iters", type=int, default=2)
    a = ap.parse_args()
    lay = os.path.join(ROOT, "artifacts", "layout")
    td = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl_lora08_T" % (a.h, a.w))
    sm = SegMap.from_json(os.path.join(lay, "%s_segmap_%dx%d.json" % (a.seg, a.h, a.w)))
    tpl = open(os.path.join(td, a.seg + ".blob"), "rb").read()
    ci_tpl = get_section(tpl, ".data.ConstIO")
    print("seg=%s ConstIO=%.1fMB params=%d" % (a.seg, len(ci_tpl)/1048576, len(sm.items)), flush=True)
    for it in range(a.iters):
        t0 = time.perf_counter()
        with safe_open(CKPT, framework="pt") as f:
            sg = next(s for s in SC.scan(f) if s[0] == a.seg)
            t1 = time.perf_counter()
            mod, inames = SC.build(f, sg, None, torch.float16)
            t2 = time.perf_counter()
            P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
            t3 = time.perf_counter()
        del mod
        ci = bytearray(ci_tpl)
        ci_view = memoryview(ci)
        arr = np.frombuffer(ci_view, "<f2")
        for name, e in sm.items.items():
            w = P[name]
            if e.kind in ("bias", "phasevec"):
                e.pack(ci_view, w)
            else:
                e.pack(arr, w)
        t4 = time.perf_counter()
        print("iter%d build=%.3f extract=%.3f repack=%.3f total=%.3f"
              % (it, t2 - t1, t3 - t2, t4 - t3, t4 - t0), flush=True)
        del P, ci, ci_view, arr
        gc.collect()

if __name__ == "__main__":
    main()