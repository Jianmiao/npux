"""诊断 in5_tr blocks.1.ff.bias 在 ConstIO 里的真实存放形态（f16 词？f32 记录？）"""
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
from npux.diffusion import seg_compile as SC
from npux.diffusion.constio import get_section
import bench.learn_seg as LS
from npux.diffusion.layout import SegMap

os.environ.setdefault("NPUX_RSS_MB", "14000")
CI_PATH = os.path.join(LS.LAY, "_in5_tr_ci.bin")


def get_ci():
    if os.path.exists(CI_PATH):
        return open(CI_PATH, "rb").read()
    with safe_open(LS.CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in5_tr")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    sh, sw = 136, 240
    for _ in range(int(seg[4])):
        sh, sw = -(-sh // 2), -(-sw // 2)
    xs = LS.inputs_for(mod, inames, sh, sw, ci=seg[3], xch=seg[8])
    ci = get_section(LS.compile_tpl(mod, inames, xs), ".data.ConstIO")
    open(CI_PATH, "wb").write(ci)
    print("saved ci", len(ci), flush=True)
    return ci


def main():
    ci = get_ci()
    print("ci bytes", len(ci), flush=True)
    arr16 = np.frombuffer(ci, "<u2")
    arr32 = np.frombuffer(ci, "<f4")

    sm5 = SegMap.from_json(os.path.join(LS.LAY, "in5_tr_segmap_136x240.json"))
    e = sm5.items["blocks.1.ff.bias"]
    pos = np.asarray(e.positions, dtype=np.int64)

    # what's in buf vs ci: diff mask
    # load P for in5 via ckpt? expensive rebuild; skip: derive from positions? just inspect ci/pos relation:
    # 1) check values at bit-probe positions: read u16 there
    w_at = arr16[pos // 2]
    print("unique u16 at bitprobe pos:", len(set(w_at.tolist())), flush=True)
    # print first 10 pos and u16 there
    print("first 10 pos", pos[:10].tolist())
    print("u16 at first 10", w_at[:10].tolist())

    # 2) look at stride: histogram of position diffs
    d = np.diff(pos)
    import collections
    print("diff hist:", collections.Counter(d.tolist()).most_common(8), flush=True)

    # 3) check whether adjacent-16-byte pattern: pos[i+1]-pos[i]==16 count
    print("step16 count:", int((d == 16).sum()), "of", d.size, flush=True)

    # 4) are there any f32 values in ci equal to float32 of f16 values? need P; rebuild cheaply from ckpt weight slice
    with safe_open(LS.CKPT, framework="pt") as f:
        keys = [k for k in f.keys() if "ff.bias" in k]
        print("ff.bias keys:", keys[:8], flush=True)


if __name__ == "__main__":
    main()