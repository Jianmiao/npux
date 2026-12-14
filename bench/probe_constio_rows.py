"""差分定位（第二步）：扫行方向，解出 (r, c) → 偏移 的完整公式。

第一步已确认：数据段内每 16 列 = 40960 个元素为一块（= 16 × 2560），
块内列偏移呈 2640/2384 锯齿，但行方向在远处对不上（(100,100) 差 64）。
本探针扫 r = 0..2048、跨块边界，把行方向的块参数测出来。
"""
import os
import struct
import sys

import numpy as np
import onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probe_constio_diff import TPL_DIR, GGUF, sec_range, compile_with  # noqa: E402
from npuforge import gguf_weights as gw  # noqa: E402
from npuforge.formats import gguf_fmt  # noqa: E402

# 全部可被 f16 精确表示、且互不相同的哨兵值（从大往小取）
SENTINELS = [32768.0, 28672.0, 24576.0, 22528.0, 20480.0, 18432.0, 16384.0,
             14336.0, 12288.0, 11264.0, 10240.0, 9216.0, 8192.0, 7168.0,
             6144.0, 5120.0, 4096.0, 3584.0, 3072.0, 2560.0, 2048.0, 1792.0,
             1536.0, 1280.0, 1024.0, 896.0, 768.0, 640.0, 512.0, 448.0,
             384.0, 320.0, 256.0, 224.0, 192.0, 160.0, 128.0, 112.0, 96.0,
             80.0, 64.0, 56.0, 48.0, 40.0, 32.0, 28.0, 24.0, 20.0, 16.0,
             12.0, 10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]

PROBES = []
for r in [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256,
          511, 512, 1023, 1024, 2047, 2048]:
    PROBES.append((r, 0))
PROBES += [(1, 1), (15, 1), (16, 1), (32, 1), (1, 15), (16, 15), (1, 16), (16, 16)]


def main():
    target = "w_z"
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

    W = real[target].copy()
    assert len(PROBES) <= len(SENTINELS)
    Wp = W.copy()
    for (r, c), v in zip(PROBES, SENTINELS):
        Wp[r, c] = v

    bA = compile_with(dict(real))
    wp = dict(real)
    wp[target] = Wp
    bB = compile_with(wp)
    o, s = sec_range(bA, ".data.ConstIO")
    A = np.frombuffer(bA[o:o + s], np.uint16)
    B = np.frombuffer(bB[o:o + s], np.uint16)
    diff = np.flatnonzero(A != B)
    print(f"差异位置 {diff.size} 个（预期 {len(PROBES)}）")

    val2coord = {np.float16(v).view(np.uint16): p for p, v in zip(PROBES, SENTINELS)}
    table = {}
    for p in diff:
        u = int(B[p])
        if u in val2coord:
            table.setdefault(val2coord[u], []).append(int(p))
        else:
            print(f"  未匹配 {p}: A={A[p]:04X} B={u:04X}")

    base = min(table[(0, 0)])
    print(f"\nbase=(0,0) → {base}\n")
    print("=== c=0 扫 r ===")
    prev = None
    for r in [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 63, 64, 127, 128,
              255, 256, 511, 512, 1023, 1024, 2047, 2048]:
        v = table.get((r, 0))
        if v is None:
            print(f"  r={r:<6} 无")
            continue
        d = v[0] - base
        delta = "" if prev is None else f"  Δ={d - prev}"
        print(f"  r={r:<6} off={d:<10}{delta}")
        prev = d

    print("\n=== 交叉验证 ===")
    for p in [(1, 1), (15, 1), (16, 1), (32, 1), (1, 15), (16, 15), (1, 16), (16, 16)]:
        v = table.get(p)
        print(f"  {str(p):<10}{v[0] - base if v else '无'}")


if __name__ == "__main__":
    main()