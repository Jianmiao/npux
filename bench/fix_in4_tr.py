"""修复 in4_tr 的 blocks.*.ff.bias 落点：改用 f32 相位槽（phasevec），复验 0 B 后覆盖 segmap。

背景：in4_tr 早于 phasevec 探测上线，blocks.0/1.ff.bias 当时被 runs-rule 按值巧合
匹配到 f16 词上（回填 0 B 但语义错）。这里重编一次 in4_tr 模板拿 ConstIO，用
find_phasevec 定位真身并复验。

用法：python bench/fix_in4_tr.py
"""
from __future__ import annotations

import gc
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bench.memguard  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from npux.diffusion import seg_compile as SC  # noqa: E402
from npux.diffusion.constio import get_section  # noqa: E402
from npux.diffusion.layout import SegMap, _KINDS  # noqa: E402
import bench.learn_seg as LS  # noqa: E402


def main():
    h, w = 136, 240
    dst = os.path.join(LS.LAY, "in4_tr_segmap_%dx%d.json" % (h, w))
    d = json.load(open(dst, encoding="utf8"))

    with safe_open(LS.CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in4_tr")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    lvl = int(seg[4])
    sh, sw = h, w
    for _ in range(lvl):
        sh, sw = -(-sh // 2), -(-sw // 2)
    xs = LS.inputs_for(mod, inames, sh, sw, ci=seg[3], xch=seg[8])
    print("[in4_tr] lvl=%d 空间 %dx%d 输入 %s" % (lvl, sh, sw,
          [tuple(x.shape) for x in xs]), flush=True)
    blob = LS.compile_tpl(mod, inames, xs)
    ci = get_section(blob, ".data.ConstIO")
    print("ci len", len(ci), flush=True)
    open(os.path.join(LS.LAY, "_in4_tr_ci.bin"), "wb").write(ci)
    P = {k: v.detach().numpy() for k, v in mod.named_parameters()}
    del blob
    gc.collect()

    changed = False
    for nm in ("blocks.0.ff.bias", "blocks.1.ff.bias"):
        pv = LS.find_phasevec(ci, P[nm])
        if pv is None:
            print("  !! 没找到 phasevec：", nm)
            continue
        print("  %s phasevec(base=%d rho=%d block=%d step=%d per=%d)"
              % (nm, pv.base, pv.rho, pv.block, pv.step, pv.period), flush=True)
        d["params"][nm] = pv.to_dict()
        changed = True

    items = {name: _KINDS[e["kind"]].from_dict(e) for name, e in d["params"].items()}
    sm = SegMap(d["seg"], d["h"], d["w"], items)
    buf = bytearray(ci)
    for name, e in sm.items.items():
        view = buf if e.kind in ("bias", "phasevec") else np.frombuffer(buf, "<f2")
        e.pack(view, P[name])
    diff = int((np.frombuffer(bytes(buf), np.uint8)
                != np.frombuffer(ci, np.uint8)).sum())
    print("回填差异 %d B（%d 参数）" % (diff, len(sm.items)), flush=True)
    if diff != 0:
        i = np.flatnonzero(np.frombuffer(bytes(buf), np.uint8)
                           != np.frombuffer(ci, np.uint8))[:20]
        print("前 20 差异字节：", i.tolist())
        return 1
    if changed:
        json.dump(d, open(dst, "w", encoding="utf8"), ensure_ascii=False, indent=1)
        print("已写回 segmap：", dst)
    rp = os.path.join(LS.LAY, "learn_report_%dx%d.json" % (h, w))
    if os.path.exists(rp):
        rep = json.load(open(rp, encoding="utf8"))
        for r in rep:
            if r.get("seg") == "in4_tr":
                r.update(ok=True, diff=0)
        json.dump(rep, open(rp, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())