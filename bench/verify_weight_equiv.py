"""任意权重语义验证：VCL 现编扰动权重 blob 的 ConstIO vs 模板 + SegMap 重打包。

这是 B4 布局完整性的硬判据：同一套扰动权重，两条路径生成的 ConstIO 必须逐字节一致。
原权重回填 0 B 并不能证明覆盖完整（漏写的槽位保留模板旧值也会 0 B），必须用扰动权重。

用法：
  python bench/verify_weight_equiv.py --seg in1_res [--h 136 --w 240] [--seed 0]
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC              # noqa: E402
from npux.diffusion.constio import get_section            # noqa: E402
from npux.diffusion.layout import SegMap                  # noqa: E402
from npux.diffusion import swap                           # noqa: E402
from bench import learn_seg as LS                             # noqa: E402
from bench.verify_segmap import _covers                       # noqa: E402


def make_perturbed(a0, rng=None):
    """确定性扰动权重（f16），保证每个元素的 f16 位型都与原值不同。

    扰动掩码随元素下标变化（只动尾数低 10 位），避免相同原值在不同槽位
    扰动后仍不可区分；同时保持有限值，不改变符号/指数。
    """
    w0 = np.float16(a0).reshape(-1)
    bits0 = w0.view(np.uint16)
    idx = np.arange(bits0.size, dtype=np.uint32)
    mask = (1 + (idx % 1023)).astype(np.uint16)
    bits = bits0 ^ mask
    return bits.view(np.float16)


def check(seg, h, w, seed=0, verbose=True, save_ref=None):
    t0 = time.time()
    lay = os.path.join(ROOT, "artifacts", "layout")
    td = os.path.join(ROOT, "artifacts", "blobs", "%dx%d_tpl" % (h, w))
    smp = os.path.join(lay, "%s_segmap_%dx%d.json" % (seg, h, w))
    tplp = os.path.join(td, "%s.blob" % seg)
    sm = SegMap.from_json(smp)
    with safe_open(LS.CKPT, framework="pt") as f:
        sg = next(s for s in SC.scan(f) if s[0] == seg)
        mod, inames = SC.build(f, sg, None, torch.float32)
    mod.eval()
    lvl = int(sg[4])
    sh, sw = h, w
    for _ in range(lvl):
        sh, sw = -(-sh // 2), -(-sw // 2)
    torch.manual_seed(seed)
    xs = LS.inputs_for(mod, inames, sh, sw, ci=sg[3], xch=sg[8])
    print("[%s] perturb seed=%d lvl=%d 空间 %dx%d 输入 %s"
          % (seg, seed, lvl, sh, sw, [tuple(x.shape) for x in xs]), flush=True)

    P2 = {}
    changed = 0
    total = 0
    for k, p in mod.named_parameters():
        a0 = p.detach().numpy()
        bits0 = np.float16(a0).reshape(-1).view(np.uint16)
        b = make_perturbed(a0)
        with torch.no_grad():
            p.copy_(torch.from_numpy(b.reshape(a0.shape).astype(np.float32)))
        bits1 = b.view(np.uint16)
        changed += int((bits0 != bits1).sum())
        total += int(bits0.size)
        P2[k] = b.reshape(a0.shape)
    print("扰动元素 %d/%d（f16 位型变化）" % (changed, total), flush=True)

    blob = LS.compile_tpl(mod, inames, xs)
    ci_ref = get_section(bytes(blob), ".data.ConstIO")
    if save_ref:
        open(save_ref, "wb").write(bytes(ci_ref))
    del blob
    gc.collect()
    print("VCL 现编完成 %.1fs, ConstIO %d B" % (time.time() - t0, len(ci_ref)), flush=True)

    tpl = open(tplp, "rb").read()
    ci0 = get_section(tpl, ".data.ConstIO")
    del tpl
    ci1 = swap.repack_constio(ci0, sm, P2)
    del P2
    gc.collect()
    a = np.frombuffer(ci_ref, np.uint8)
    b = np.frombuffer(ci1, np.uint8)
    if a.size != b.size:
        print("ConstIO 大小不一致: ref=%d swap=%d" % (a.size, b.size))
        return None
    dif = np.nonzero(a != b)[0]
    nd = int(dif.size)
    print("[%s] 任意权重 ConstIO 差异 %d B (ConstIO %d B)" % (seg, nd, a.size), flush=True)
    if nd and verbose:
        # 按 16B chunk 汇总
        chunks = np.unique(dif // 16)
        print("  差异 16B chunk 数 = %d；前 15 个差异字节：" % chunks.size)
        for off in dif[:15]:
            off = int(off)
            hits = []
            for nm, e in sm.items.items():
                try:
                    if _covers(e, off):
                        hits.append((nm, e.kind))
                except Exception:
                    pass
            lo = max(0, off - 4)
            hi = min(a.size, off + 8)
            print("    off=%d tmpl=%s ref=%s hits=%s"
                  % (off, a[lo:hi].tobytes().hex(), b[lo:hi].tobytes().hex(), hits))
        # 粗分区间
        for lo in range(0, a.size, max(1, a.size // 8)):
            hi = min(a.size, lo + max(1, a.size // 8))
            c = int(((dif >= lo) & (dif < hi)).sum())
            if c:
                print("    [%d,%d) diff=%d" % (lo, hi, c))
    print("用时 %.1fs" % (time.time() - t0), flush=True)
    return nd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--h", type=int, default=136)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-ref", default=None)
    a = ap.parse_args()
    nd = check(a.seg, a.h, a.w, a.seed, save_ref=a.save_ref)
    sys.exit(0 if nd == 0 else 2)


if __name__ == "__main__":
    main()