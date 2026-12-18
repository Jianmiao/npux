"""分解 fast 实时翻译 24 段的耗时（原地 bytearray 路径）：模板读盘 / segmap / 原始权重打包 / 建图 / close。"""
from __future__ import annotations
import os, sys, time, gc, json
from pathlib import Path

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NPUX_RSS_MB", "14000")

from safetensors import safe_open
from npux.diffusion.roll_runtime import RollingUNetRuntime
from npux.diffusion.tpl_runtime import TemplateUNetRuntime
from npux.diffusion.constio import sections
from npux.diffusion.layout import SegMap
from npux.diffusion.raw_translate import fast_repack_constio_into

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
CACHE_DIR = ROOT / "artifacts" / "blobs" / "136x240_tpl_lora08_T"
TPL_DIR = ROOT / "artifacts" / "blobs" / "136x240_tpl"
LAY_DIR = ROOT / "artifacts" / "layout"


def main():
    passes = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    rt = TemplateUNetRuntime(CKPT, str(TPL_DIR), str(LAY_DIR), (136, 240),
                             loras=[], transpose=True, cache_dir=str(CACHE_DIR))
    all_names = [p.stem for p in sorted(CACHE_DIR.glob("*.blob"))]
    rt.load(skip_names=all_names, post_load=None)
    runner = RollingUNetRuntime(rt, str(CACHE_DIR), keep_names=(), prefetch_depth=1,
                                realtime=True, fast=True, log=lambda *a: None)
    names = [p[0] for p in runner.plan]
    rows = []
    for p in range(passes):
        print("=== pass %d ===" % p, flush=True)
        tot = dict(tpl=0.0, sm=0.0, repack=0.0, load=0.0, close=0.0, total=0.0)
        for name in names:
            r = rt
            sg = runner._seg_by_name[name]
            t0 = time.perf_counter()
            tpl_path = os.path.join(r.tpl_dir, name + ".blob")
            buf = bytearray(os.path.getsize(tpl_path))
            with open(tpl_path, "rb") as tf:
                tf.readinto(buf)
            t1 = time.perf_counter()
            _p, off, size = sections(buf)[".data.ConstIO"]
            sm = SegMap.from_json(os.path.join(r.lay_dir, "%s_segmap_%dx%d.json" % (name, r.H, r.W)))
            t2 = time.perf_counter()
            with safe_open(r.ckpt, framework="pt") as f:
                fast_repack_constio_into(buf, off, size, sm, f, sg, r.transpose)
            t3 = time.perf_counter()
            del sm, sg
            net = r.rt.load_buffer(buf)
            del buf
            t4 = time.perf_counter()
            net.close()
            del net
            if p == passes - 1:
                gc.collect()
            t5 = time.perf_counter()
            d = dict(tpl=t1-t0, sm=t2-t1, repack=t3-t2, load=t4-t3, close=t5-t4, total=t5-t0)
            rows.append((p, name, d))
            print("%d %-8s total=%6.2f tpl=%5.2f sm=%5.2f repack=%5.2f load=%5.2f close=%5.2f" %
                  (p, name, d["total"], d["tpl"], d["sm"], d["repack"], d["load"], d["close"]), flush=True)
            for k in tot: tot[k] += d[k]
        print("PASS %d TOTAL %.2fs  %s" % (p, tot["total"], " ".join("%s=%.2f" % (k, tot[k]) for k in ("tpl","sm","repack","load","close"))), flush=True)
    out = ROOT / "artifacts" / "layout" / "_prof_fast_translate_all_inplace.json"
    json.dump([{"pass": p, "name": n, **d} for p, n, d in rows], open(out, "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()