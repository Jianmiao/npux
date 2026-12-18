"""修复 in5_tr 的 ff.bias 落点：改用 f32 相位槽（phasevec），复验回填 0 B 后覆盖 segmap。

用法：python bench/fix_in5_tr2.py
复用 artifacts/layout/_in5_tr_ci.bin（若不存在则重编模板）。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from npux.diffusion import seg_compile as SC  # noqa: E402
from npux.diffusion.layout import SegMap, PhaseVec  # noqa: E402
import bench.learn_seg as LS  # noqa: E402


def main():
    h, w = 136, 240
    dst = os.path.join(LS.LAY, "in5_tr_segmap_%dx%d.json" % (h, w))
    d = json.load(open(dst, encoding="utf8"))
    ci = open(os.path.join(LS.LAY, "_in5_tr_ci.bin"), "rb").read()

    with safe_open(LS.CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in5_tr")
        mod, inames = SC.build(f, seg, None, torch.float32)
    P = {k: v.detach().numpy() for k, v in mod.named_parameters()}

    for nm, base in (("blocks.0.ff.bias", 19573484), ("blocks.1.ff.bias", 39766764)):
        e = PhaseVec(640, 320, 640, 32, 1, 10, base)
        d["params"][nm] = e.to_dict()

    sm = SegMap.from_json_dict(d) if hasattr(SegMap, "from_json_dict") else None
    items = {}
    from npux.diffusion.layout import _KINDS
    for name, e in d["params"].items():
        items[name] = _KINDS[e["kind"]].from_dict(e)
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
    json.dump(d, open(dst, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("已写回 segmap：", dst)

    rp = os.path.join(LS.LAY, "learn_report_%dx%d.json" % (h, w))
    if os.path.exists(rp):
        rep = json.load(open(rp, encoding="utf8"))
        for r in rep:
            if r.get("seg") == "in5_tr":
                r.update(ok=True, diff=0)
        json.dump(rep, open(rp, "w", encoding="utf8"), ensure_ascii=False, indent=1)
        print("learn_report 已更新 in5_tr → ok=True diff=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())