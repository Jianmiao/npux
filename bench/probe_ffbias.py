"""实验：把 in5_tr 的 blocks.1.ff.bias 改成哨兵值重编，diff ConstIO 看它到底存在哪、什么编码。"""
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
from npux.diffusion import seg_compile as SC
from npux.diffusion.constio import get_section
import bench.learn_seg as LS

os.environ.setdefault("NPUX_RSS_MB", "14000")
CI_PATH = os.path.join(LS.LAY, "_in5_tr_ci.bin")


def main():
    ci0 = open(CI_PATH, "rb").read()
    with safe_open(LS.CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in5_tr")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    sh, sw = 136, 240
    for _ in range(int(seg[4])):
        sh, sw = -(-sh // 2), -(-sw // 2)
    xs = LS.inputs_for(mod, inames, sh, sw, ci=seg[3], xch=seg[8])

    # 原值
    orig = mod.get_parameter("blocks.1.ff.bias").detach().clone()
    # 哨兵：全部 +0.5（可逆，易辨认）——改完重编
    with torch.no_grad():
        mod.get_parameter("blocks.1.ff.bias").add_(0.5)
    ci1 = get_section(LS.compile_tpl(mod, inames, xs), ".data.ConstIO")
    print("ci0", len(ci0), "ci1", len(ci1), flush=True)
    a = np.frombuffer(ci0, np.uint8)
    b = np.frombuffer(ci1, np.uint8)
    nd = (a != b)
    print("diff bytes:", int(nd.sum()), flush=True)
    idx = np.flatnonzero(nd)
    if idx.size:
        # 分组
        brk = np.flatnonzero(np.diff(idx) > 1)
        starts = np.r_[idx[0], idx[brk + 1]]
        ends = np.r_[idx[brk], idx[-1]]
        print("n ranges", len(starts), "first 20 ranges:", [(int(s), int(e)) for s, e in zip(starts[:20], ends[:20])], flush=True)
        print("range sizes hist:", np.unique(ends - starts + 1, return_counts=True), flush=True)
    # 打印前 16 个 diff 位置的原始/新字节
    for p in idx[:16].tolist():
        print("  off=%d old=%02x new=%02x" % (p, a[p], b[p]), flush=True)

    # 比较原值和的 f32/f16 编码
    w = orig.numpy().astype(np.float32).reshape(-1)
    print("orig ff.bias first 6 f32:", w[:6].tolist())
    # 对每个 diff 范围起点，检查是否是 f32 数组
    if idx.size:
        buf0 = np.frombuffer(ci0, "<f4")
        buf1 = np.frombuffer(ci1, "<f4")
        j = np.flatnonzero(buf0 != buf1)
        print("f32-aligned diff count:", int(j.size), "first10 idx:", j[:10].tolist(), flush=True)
        for k in j[:8].tolist():
            print("   f32@%d old=%.8f new=%.8f" % (k * 4, float(buf0[k]), float(buf1[k])), flush=True)


if __name__ == "__main__":
    main()