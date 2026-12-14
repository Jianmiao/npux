"""终验：学置换 → 灌另一层权重 → 与真编译的 blob 逐字节比对。

如果 ConstIO 完全一致，说明 packer 成立了：以后同一拓扑的层不必再编译，
直接拿模板 blob 换权重即可，冷启动时间从"每层编译"降到"每层 memcpy"。
"""
import hashlib
import os
import struct
import sys

import numpy as np
import onnx

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import TPL_DIR, GGUF, sec_range, compile_with  # noqa: E402
from npuforge import gguf_weights as gw  # noqa: E402
from npuforge.formats import gguf_fmt  # noqa: E402

TARGET = "w_z"
LAYER_A = 0
LAYER_B = 1
CAND = [0, -256, 256, -512, 512, -528, 528]


def slot(r):
    q, r0 = divmod(r, 512)
    if r0 < 240:
        d = r0
    elif r0 < 256:
        d = r0 - 256
    elif r0 < 488:
        d = r0 + 8
    else:
        d = r0 - 248
    return 528 * q + d


def model_positions(R, C, base):
    rr = np.arange(R, dtype=np.int64)[:, None]
    cc = np.arange(C, dtype=np.int64)[None, :]
    return base + 2560 * cc + (80 * cc) % 256 + np.array([slot(r) for r in range(R)])[:, None]


def load_layer(li):
    m0 = onnx.load(os.path.join(TPL_DIR, "dec_prefix_L0.onnx"), load_external_data=False)
    dims = {i.name: (list(i.dims), onnx.helper.tensor_dtype_to_np_dtype(i.data_type))
            for i in m0.graph.initializer if i.name in gw.LINEAR_PREFIX}
    g = gguf_fmt.GGUFFile(GGUF)
    out = {}
    for nm, key in gw.LINEAR_PREFIX.items():
        if nm not in dims:
            continue
        a = gw._hf_layout(g, key, li)
        if key in gw.MINUS_ONE:
            a = a - 1.0
        out[nm] = gw._fit(a, dims[nm][0], dims[nm][1])
    g.close()
    return out


def learn(C16, W, base):
    """从模板 ConstIO 里为每个元素定出真实槽位（带冲突消解），返回扁平位置数组。"""
    R, C = W.shape
    P = model_positions(R, C, base)
    flat = W.astype(np.float16).view(np.uint16).ravel()
    Pf = P.ravel()
    n = flat.size
    cands = []
    for d in CAND:
        idx = np.clip(Pf + d, 0, C16.size - 1)
        cands.append(np.where(C16[idx] == flat, idx, -1))
    cands = np.stack(cands, axis=1)          # (n, len(CAND))
    pos = np.full(n, -1, dtype=np.int64)
    used = np.zeros(C16.size, dtype=bool)

    # 第一轮：只有唯一候选的（绝大多数）
    ok = (cands >= 0)
    ncnt = ok.sum(axis=1)
    solo = np.flatnonzero(ncnt == 1)
    sel = cands[solo][ok[solo]]
    pos[solo] = sel
    used[sel] = True

    # 第二轮：多候选的，挑一个还没被占的
    multi = np.flatnonzero(ncnt > 1)
    picked = 0
    for i in multi:
        for j in range(cands.shape[1]):
            p = cands[i, j]
            if p >= 0 and not used[p]:
                pos[i] = p
                used[p] = True
                picked += 1
                break
    print(f"  唯一候选 {solo.size}，多候选 {multi.size}（已消解 {picked}），仍无解 {int((pos < 0).sum())}")
    return pos


def main():
    blob = open(r"H:\npuforge_w9\dec_prefix_L0_f32.blob", "rb").read()
    o, s = sec_range(blob, ".data.ConstIO")
    C16 = np.frombuffer(blob[o:o + s], np.uint16)
    base = 21356672

    WA = load_layer(LAYER_A)[TARGET].astype(np.float32)
    WB = load_layer(LAYER_B)[TARGET].astype(np.float32)

    pos = learn(C16, WA, base)
    R, C = WA.shape
    miss = int((pos < 0).sum())
    uniq = np.unique(pos[pos >= 0]).size
    print(f"学置换：{R}x{C}，未定位 {miss}，不同槽位 {uniq} / {R * C}")
    if uniq != R * C:
        dup = R * C - uniq
        print(f"  ⚠ 有 {dup} 个槽位冲突，需要解冲突")

    patched = bytearray(blob)
    arr = np.frombuffer(bytes(patched[o:o + s]), np.uint16).copy()
    wb = WB.astype(np.float16).view(np.uint16).ravel()
    arr[pos] = wb
    patched[o:o + s] = arr.tobytes()

    real = compile_with(load_layer(LAYER_B))
    o2, s2 = sec_range(real, ".data.ConstIO")
    lo, hi = base, base + R * C          # 只比 w_z 占据的这一段
    A = np.frombuffer(bytes(patched[o:o + s]), np.uint16)[lo:hi]
    B = np.frombuffer(real[o2:o2 + s2], np.uint16)[lo:hi]
    same = np.array_equal(A, B)
    print(f"\nw_z 区间 [{lo}, {hi}) 共 {A.size} 个元素，逐字节一致: {same}")
    if not same:
        d = np.flatnonzero(A != B)
        print(f"  差异 {d.size} / {A.size}（{d.size/A.size*100:.6f}%）")
        for p in d[:5]:
            r, c = divmod(int(p), R)
            print(f"  位置 {p}: 打补丁 {A[p]:04X} / 真编 {B[p]:04X}")
    else:
        print(f"  sha256 {hashlib.sha256(A.tobytes()).hexdigest()[:16]} …")
        print("  → packer 成立：同拓扑层直接换权重，无需再编译")


if __name__ == "__main__":
    main()