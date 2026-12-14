"""双模板学置换 → 灌第三层权重 → 与真编译逐字节比对。

单模板的歧义（同值元素互换）用两个模板的候选集交集合掉。
每个拓扑只付一次"两张图"的编译成本，之后同拓扑的层全部免编译。
"""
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
CAND = [0, -256, 256, -512, 512, -528, 528]
BASE = 21356672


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


def model_bases(R, C):
    cc = np.arange(C, dtype=np.int64)[None, :]
    rr = np.arange(R, dtype=np.int64)[:, None]
    sl = np.array([slot(r) for r in range(R)], dtype=np.int64)[:, None]
    return 2560 * cc + (80 * cc) % 256 + sl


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


def cand_matrix(C16, W, Pb, base):
    flat = W.astype(np.float16).view(np.uint16).ravel()
    Pf = (Pb + base).ravel()
    cols = []
    for d in CAND:
        idx = np.clip(Pf + d, 0, C16.size - 1)
        cols.append(np.where(C16[idx] == flat, idx, -1))
    return np.stack(cols, axis=1)


def learn(C16a, Wa, C16b, Wb, Pb):
    """双模板学置换。先按"两模板同一偏移都命中"批量认领，剩下少数再逐个解。"""
    fa = Wa.astype(np.float16).view(np.uint16).ravel()
    fb = Wb.astype(np.float16).view(np.uint16).ravel()
    Pf = (Pb + BASE).ravel()
    n = fa.size
    pos = np.full(n, -1, dtype=np.int64)
    used = np.zeros(C16a.size, dtype=bool)

    for d in CAND:
        idx = np.clip(Pf + d, 0, C16a.size - 1)
        free = pos < 0
        ok = (C16a[idx] == fa) & (C16b[idx] == fb) & free
        if not ok.any():
            continue
        sel = idx[ok]
        # 同一偏移下若槽位重复，只保留第一个（后面还有逐点补救）
        keep = np.ones(sel.size, dtype=bool)
        uniq, inv, cnt = np.unique(sel, return_inverse=True, return_counts=True)
        dup = np.isin(inv, np.flatnonzero(cnt > 1))
        keep[dup] = False
        rows = np.flatnonzero(ok)[keep]
        pos[rows] = idx[rows]
        used[pos[rows]] = True

    left = np.flatnonzero(pos < 0)
    print(f"  批量认领 {n - left.size}，待解 {left.size}")
    fixed = 0
    for i in left:
        sa = {int(p) for d in CAND for p in [np.clip(int(Pf[i]) + d, 0, C16a.size - 1)]
              if C16a[int(p)] == fa[i]}
        sb = {int(p) for d in CAND for p in [np.clip(int(Pf[i]) + d, 0, C16a.size - 1)]
              if C16b[int(p)] == fb[i]}
        for p in sorted(sa & sb):
            if not used[p]:
                pos[i] = p
                used[p] = True
                fixed += 1
                break
    print(f"  逐点补 {fixed}，仍无解 {int((pos < 0).sum())}")
    return pos


def main():
    b0 = open(r"H:\npuforge_w9\dec_prefix_L0_f32.blob", "rb").read()
    o0, s0 = sec_range(b0, ".data.ConstIO")
    C0 = np.frombuffer(b0[o0:o0 + s0], np.uint16)

    W0 = load_layer(0)[TARGET].astype(np.float32)
    W1 = load_layer(1)[TARGET].astype(np.float32)
    W2 = load_layer(2)[TARGET].astype(np.float32)
    R, C = W0.shape

    b1 = compile_with(load_layer(1))
    o1, s1 = sec_range(b1, ".data.ConstIO")
    C1 = np.frombuffer(b1[o1:o1 + s1], np.uint16)

    Pb = model_bases(R, C)
    print("学置换（双模板）")
    pos = learn(C0, W0, C1, W1, Pb)
    uniq = np.unique(pos[pos >= 0]).size
    print(f"  不同槽位 {uniq} / {R * C}")

    patched = bytearray(b0)
    arr = np.frombuffer(bytes(patched[o0:o0 + s0]), np.uint16).copy()
    arr[pos] = W2.astype(np.float16).view(np.uint16).ravel()
    patched[o0:o0 + s0] = arr.tobytes()

    b2 = compile_with(load_layer(2))
    o2, s2 = sec_range(b2, ".data.ConstIO")
    lo, hi = BASE, BASE + R * C
    A = np.frombuffer(bytes(patched[o0:o0 + s0]), np.uint16)[lo:hi]
    B = np.frombuffer(b2[o2:o2 + s2], np.uint16)[lo:hi]
    same = np.array_equal(A, B)
    print(f"\n用模板+置换生成 layer2 的 w_z：与真编译逐字节一致 = {same}")
    if not same:
        d = np.flatnonzero(A != B)
        print(f"  差异 {d.size} / {A.size}（{d.size/A.size*100:.6f}%）")
        for p in d[:5]:
            print(f"   {p}: 补丁 {A[p]:04X} / 真编 {B[p]:04X}")
    else:
        print("  → 同拓扑层可完全免编译")


if __name__ == "__main__":
    main()