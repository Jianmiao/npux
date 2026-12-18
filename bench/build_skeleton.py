"""稀疏模板 skeleton 缓存：离线生成、运行时重建零初始化 blob 骨架。

对每个段，拿模板 blob 做两次 fast_repack（目标分别填 0x00 / 0xFF）得到
fast_repack 实际会覆写的字节集合 written；模板 ConstIO 里 written 之外
的非零字节就是必须保留的元数据/残量。缓存只存：

  <name>.hdr.z   模板 [0:ConstIO.off] 的 zlib(level=1) 压缩
  <name>.tail     模板 ConstIO 之后的尾巴（若有）
  <name>.resid.npz  ConstIO 内未被覆写且非零的 (idx uint32, val uint8)
  index.json     每段的 blob 大小 / ConstIO off,size / 残量数量

运行时只需 bytearray(blob_size) + 解压 header + fancy-index 填残量，
再走原有 fast_repack_constio_into，省掉每步从盘上读 5.2GB 模板。
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))

import numpy as np
from safetensors import safe_open

from npux.diffusion.constio import sections
from npux.diffusion.layout import SegMap
from npux.diffusion.raw_translate import fast_repack_constio_into
from npux.diffusion.tpl_runtime import TemplateUNetRuntime

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
TPL_DIR = ROOT / "artifacts" / "blobs" / "136x240_tpl"
LORA_CACHE = ROOT / "artifacts" / "blobs" / "136x240_tpl_lora08_T"
LAY_DIR = ROOT / "artifacts" / "layout"
OUT_DIR = ROOT / "artifacts" / "blobs" / "136x240_skeleton"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rt = TemplateUNetRuntime(CKPT, str(TPL_DIR), str(LAY_DIR), (136, 240),
                             loras=[], transpose=True, cache_dir=str(LORA_CACHE))
    all_names = [p.stem for p in sorted(LORA_CACHE.glob("*.blob"))]
    rt.load(skip_names=all_names, post_load=None)
    seg_by = {sg[0]: sg for sg in rt.segs}

    index = {}
    t_all = time.perf_counter()
    with safe_open(CKPT, framework="pt") as f:
        for name in all_names:
            t0 = time.perf_counter()
            tp = TPL_DIR / (name + ".blob")
            tpl = tp.read_bytes()
            _p, off, size = sections(tpl)[".data.ConstIO"]
            sm = SegMap.from_json(str(LAY_DIR / ("%s_segmap_136x240.json" % name)))
            sg = seg_by[name]
            b0 = bytearray(size)
            b1 = bytearray(b"\xff") * size
            fast_repack_constio_into(b0, 0, size, sm, f, sg, True)
            fast_repack_constio_into(b1, 0, size, sm, f, sg, True)
            written = np.frombuffer(b0, dtype=np.uint8) == np.frombuffer(b1, dtype=np.uint8)
            ci = np.frombuffer(tpl, dtype=np.uint8, count=size, offset=off)
            idx = np.flatnonzero(~written & (ci != 0)).astype(np.uint32)
            vals = ci[idx].copy()
            del b0, b1, written, ci, sm

            hdr = tpl[:off]
            tail = tpl[off + size:]
            (OUT_DIR / (name + ".hdr.z")).write_bytes(zlib.compress(hdr, 1))
            if tail:
                (OUT_DIR / (name + ".tail.z")).write_bytes(zlib.compress(tail, 1))
            np.savez(OUT_DIR / (name + ".resid.npz"), idx=idx, val=vals)
            index[name] = dict(blob_size=len(tpl), off=off, ci_size=size,
                               hdr_size=len(hdr), hdr_z_size=os.path.getsize(OUT_DIR / (name + ".hdr.z")),
                               tail_size=len(tail),
                               tail_z_size=os.path.getsize(OUT_DIR / (name + ".tail.z")) if tail else 0,
                               n_resid=int(idx.size))
            print("%-8s blob=%6.1fMB hdr=%.1f->%.1fMB resid %d bytes %.2fs" % (
                name, len(tpl) / 1e6, len(hdr) / 1e6,
                index[name]["hdr_z_size"] / 1e6, idx.size, time.perf_counter() - t0), flush=True)
    (OUT_DIR / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    tot = sum(v["hdr_z_size"] + v["n_resid"] + v["tail_size"] for v in index.values())
    tot_mem = sum(v["blob_size"] for v in index.values())
    print("done: %d segs, skeleton cache %.1fMB on disk (orig %.1fMB), %.1fs" %
          (len(index), tot / 1e6, sum(os.path.getsize(p) for p in glob.glob(str(TPL_DIR / "*.blob"))) / 1e6,
           time.perf_counter() - t_all), flush=True)


if __name__ == "__main__":
    main()