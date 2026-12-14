"""差分定位（第三步）：高密度扫描，一次编一张图放 256 个探针。

前两步确认：16 列 = 40960 元素为一块；c 方向块内锯齿；行方向 r<256 连续，
但 r=256 跳到 264、r=511 又落回 263 —— 说明行方向是一个"带洞"的置换，
需要整段扫出来才能看出周期。本探针把 r=0..255 全打一遍。
"""
import os
import sys

import numpy as np
import onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import TPL_DIR, GGUF, sec_range, compile_with  # noqa: E402
from npuforge import gguf_weights as gw  # noqa: E402
from npuforge.formats import gguf_fmt  # noqa: E402


def sentinels(n):
    """生成 n 个能被 f16 精确保留、互不相同的值（4096 起步，步长 4）。"""
    c = []
    v = 4096.0
    while len(c) < n:
        if np.float16(v).astype(np.float32) == v:
            c.append(v)
        v += 4.0
    return c


def load_real():
    m0 = onnx.load(os.path.join(TPL_DIR, "dec_prefix_L0.onnx"), load_external_data=False)
    dims = {i.name: (list(i.dims), onnx.helper.tensor_dtype_to_np_dtype(i.data_type))
            for i in m0.graph.initializer if i.name in gw.LINEAR_PREFIX}
    g = gguf_fmt.GGUFFile(GGUF)
    real = {}
    for nm, key in gw.LINEAR_PREFIX.items():
        if nm not in dims:
            continue
        a = gw._hf_layout(g, key, 0)
        if key in gw.MINUS_ONE:
            a = a - 1.0
        real[nm] = gw._fit(a, dims[nm][0], dims[nm][1])
    g.close()
    return real


def probe_map(real, target, probes, base_blob, base_range):
    W = real[target].copy()
    vals = sentinels(len(probes))
    Wp = W.copy()
    for (r, c), v in zip(probes, vals):
        Wp[r, c] = v
    wp = dict(real)
    wp[target] = Wp
    bB = compile_with(wp)
    o, s = base_range
    A = np.frombuffer(base_blob[o:o + s], np.uint16)
    B = np.frombuffer(bB[o:o + s], np.uint16)
    diff = np.flatnonzero(A != B)
    val2coord = {np.float16(v).view(np.uint16): p for p, v in zip(probes, vals)}
    table = {}
    for p in diff:
        u = int(B[p])
        if u in val2coord:
            table.setdefault(val2coord[u], []).append(int(p))
    print(f"  差异 {diff.size} 个 / 探针 {len(probes)} 个，命中 {len(table)} 个")
    return table


def main():
    target = "w_z"
    real = load_real()
    bA = compile_with(dict(real))
    rng = sec_range(bA, ".data.ConstIO")
    base0 = None

    print("[A] c=0, r=0..255")
    pA = [(r, 0) for r in range(256)]
    tA = probe_map(real, target, pA, bA, rng)
    base0 = min(v[0] for v in tA.values())
    rowA = [tA[(r, 0)][0] - base0 if (r, 0) in tA else None for r in range(256)]
    print("  前 40 行:", rowA[:40])
    # 找周期：比较 rowA 与自身平移
    for per in [8, 16, 32, 64, 128]:
        ok = all(rowA[i] == rowA[i % per] + (i // per) * (rowA[per] - rowA[0])
                 for i in range(per, 256) if rowA[i] is not None)
        print(f"  周期 {per}: {'吻合' if ok else '不吻合'}")

    print("\n[B] c=0, r=2048..2303")
    pB = [(r, 0) for r in range(2048, 2304)]
    tB = probe_map(real, target, pB, bA, rng)
    baseB = min(v[0] for v in tB.values())
    rowB = [tB[(r, 0)][0] - baseB if (r, 0) in tB else None for r in range(2048, 2304)]
    print("  前 40 行:", rowB[:40])
    if rowA[0] is not None and rowB[0] is not None:
        print(f"  B 段起点相对 A 段起点: {baseB - base0}")

    print("\n[C] c=1 / c=15 / c=16, r=0..63")
    probes = []
    for c in (1, 15, 16):
        probes += [(r, c) for r in range(64)]
    tC = probe_map(real, target, probes, bA, rng)
    for c in (1, 15, 16):
        seq = [tC[(r, c)][0] - base0 if (r, c) in tC else None for r in range(64)]
        print(f"  c={c}: {seq[:40]}")


if __name__ == "__main__":
    main()