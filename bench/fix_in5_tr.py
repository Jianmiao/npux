"""修 in5_tr：blocks.1.ff.bias 上次走 bit-probe 得到的位置回填差 1275 B。
思路：重编 in5_tr 模板拿 ConstIO，然后用 in4_tr 同 shape 的 segmap 里该参数的落点试写，
若逐字节一致则用 in4 的落点修补 in5 的 segmap。
"""
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
from npux.diffusion import seg_compile as SC
from npux.diffusion.constio import get_section
import bench.learn_seg as LS
from npux.diffusion.layout import SegMap, SlotVec

os.environ.setdefault("NPUX_RSS_MB", "14000")


def recheck(ci, sm, P):
    buf = bytearray(ci)
    for name, e in sm.items.items():
        view = buf if e.kind == "bias" else np.frombuffer(buf, "<f2")
        e.pack(view, P[name])
    a = np.frombuffer(bytes(buf), np.uint8)
    b = np.frombuffer(ci, np.uint8)
    return int((a != b).sum()), buf


def main():
    with safe_open(LS.CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in5_tr")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    lvl = int(seg[4])
    sh, sw = 136, 240
    for _ in range(lvl):
        sh, sw = -(-sh // 2), -(-sw // 2)
    xs = LS.inputs_for(mod, inames, sh, sw, ci=seg[3], xch=seg[8])
    blob = LS.compile_tpl(mod, inames, xs)
    ci = get_section(blob, ".data.ConstIO")
    print("ConstIO len", len(ci), flush=True)
    P = {k: v.detach().numpy() for k, v in mod.named_parameters()}

    sm5 = SegMap.from_json(os.path.join(LS.LAY, "in5_tr_segmap_136x240.json"))
    sm4 = SegMap.from_json(os.path.join(LS.LAY, "in4_tr_segmap_136x240.json"))

    d0, _ = recheck(ci, sm5, P)
    print("baseline diff (in5 segmap as-is):", d0, flush=True)

    # 1) try in4's positions for blocks.1.ff.bias
    fb = np.float16(P["blocks.1.ff.bias"]).reshape(-1).view(np.uint16)
    e4 = sm4.items["blocks.1.ff.bias"]
    e5 = sm5.items["blocks.1.ff.bias"]
    print("in4 kind", e4.kind, "in5 kind", e5.kind, flush=True)
    pos4 = list(e4.positions)
    arr_w = np.frombuffer(ci, "<u2")
    hit = sum(1 for i, p in enumerate(pos4) if int(arr_w[p // 2]) == int(fb[i]))
    print("in4 positions value-match in in5 ci: %d/%d" % (hit, len(pos4)), flush=True)
    sm_test = SegMap(sm5.seg, sm5.h, sm5.w, dict(sm5.items))
    sm_test.items["blocks.1.ff.bias"] = SlotVec(pos4)
    d1, buf1 = recheck(ci, sm_test, P)
    print("with in4 positions diff:", d1, flush=True)
    if d1 == 0:
        sm_test.to_json(os.path.join(LS.LAY, "in5_tr_segmap_136x240.json"))
        print("PATCHED -> in5_tr segmap saved", flush=True)
        return

    # 2) diagnostic: where are ff.bias values in ci?
    bits = fb
    # count occurrences of each value among u16 words (sampled)
    idx_vals = {}
    import collections
    cnt = collections.Counter()
    samp = bits[:64]
    for v in samp.tolist():
        cnt[int(v)] = int((arr_w == v).sum())
    print("in5 ff.bias first64 value occurrences in ci:", list(cnt.items())[:16], flush=True)
    print("in5 ff.bias distinct values:", len(set(bits.tolist())), flush=True)

    # compare in4/in5 ff.bias value equality
    fb4 = np.float16(P.get("blocks.1.ff.bias")).reshape(-1).view(np.uint16)
    print("in5 fb min/max/first8:", fb[:8].tolist(), flush=True)
    print("diag done", flush=True)


if __name__ == "__main__":
    main()