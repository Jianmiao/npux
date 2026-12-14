"""反解 .data.ConstIO 的落位规则。

思路：把某一个权重张量填成「值 = 该元素的行优先下标」，其余张量全零，编一张图。
blob 的数据段里那串 0,1,2,3... 一旦被找到，就等价于拿到了
    NPU 字节位置 → 原始 (r,c) 下标
的完整映射。剩下的活只是把这个映射写成一条可复现的公式。

f32 能精确表示的整数上界是 2^24 = 16,777,216，所以单个张量元素数必须小于它。
"""
import os
import struct
import sys

import numpy as np
import onnx

from npuforge import gguf_weights as gw, vcl
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

TPL_DIR = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"


def sec_range(blob, name):
    shoff = struct.unpack_from("<Q", blob, 0x28)[0]
    es = struct.unpack_from("<H", blob, 0x3A)[0]
    n = struct.unpack_from("<H", blob, 0x3C)[0]
    si = struct.unpack_from("<H", blob, 0x3E)[0]
    S = []
    for i in range(n):
        o = shoff + i * es
        ni, ty, fl, ad, off, sz = struct.unpack_from("<IIQQQQ", blob, o)
        S.append([ni, off, sz])
    so = S[si][1]
    for s in S:
        e = blob.find(b"\x00", so + s[0])
        s.append(blob[so + s[0]:e].decode(errors="replace"))
    for s in S:
        if s[3] == name:
            return s[1], s[2]
    raise KeyError(name)


def build_with(target, values, name="dec_prefix_L0"):
    """只有 target 张量有值，其余大权重全零；小常量（shape/axis/perm）原样保留。"""
    m = onnx.load(os.path.join(TPL_DIR, name + ".onnx"), load_external_data=False)
    by = {i.name: i for i in m.graph.initializer}
    for nm in gw.LINEAR_PREFIX:
        init = by.get(nm)
        if init is None:
            continue
        arr = values.astype(np.float32) if nm == target else np.zeros(init.dims, np.float32)
        m.graph.initializer.remove(init)
        m.graph.initializer.append(onnx.numpy_helper.from_array(arr, nm))

    gr = OnnxFrontend().load_proto(m, name)
    xml, wbin = export_ir(gr, weight_dtype="float32")
    ins = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.inputs)]
    outs = [vcl.TensorSpec(i, "f32", len(t.shape)) for i, t in enumerate(gr.outputs)]
    return vcl.Compiler().compile(xml, wbin, ins, outs)


def analyse(target, shape):
    n = int(np.prod(shape))
    assert n <= 1 << 24, f"{n} 超过 f32 精确整数上限"
    vals = (np.arange(n, dtype=np.float32) + 1.0).reshape(shape)
    blob = build_with(target, vals)
    off, size = sec_range(blob, ".data.ConstIO")
    f = np.frombuffer(blob[off:off + size], np.float32)

    lo, hi = 1.0, float(n)
    mask = (f >= lo) & (f <= hi)
    pos = np.flatnonzero(mask)
    got = f[pos].astype(np.int64) - 1
    print(f"\n=== {target} {shape} N={n} ===")
    print(f"数据段 {size/2**20:.1f} MB / {f.size} 个 f32；指纹命中 {pos.size} 个值")
    print(f"位置区间 [{pos.min()} , {pos.max()}]  跨度 {pos.max()-pos.min()+1}  连续={pos.size == pos.max()-pos.min()+1}")
    if pos.size != n:
        print("!! 命中数不等于 N，说明权重被拆分/压缩了，先不再往下推")
        return

    table = np.full(n, -1, np.int64)
    table[got] = pos - pos.min()      # 下标 → 段内偏移
    if (table < 0).any():
        print("!! 有下标没找到，放弃")
        return

    print(f"段内起始偏移 {pos.min()}（元素）")
    print("前 16 个字节位置对应的下标：", table[:16].tolist())
    # 结构探测：相邻下标的位置步长
    d = np.diff(table)
    uniq, cnt = np.unique(d, return_counts=True)
    order = np.argsort(-cnt)[:6]
    print("相邻下标的位置步长（前 6 种）：", [(int(uniq[i]), int(cnt[i])) for i in order])

    # 常见假设：按 (r,c) 行优先，检查位置是否等于某个仿射组合
    if len(shape) == 2:
        R, C = shape
        idx = np.arange(n)
        r, c = idx // C, idx % C
        for name, expr in (
            ("r*C+c (行优先)", r * C + c),
            ("c*R+r (列主序)", c * R + r),
        ):
            ok = int((table == expr).sum())
            print(f"  假设 {name}: 吻合 {ok}/{n}")
        # 分块探测：把 table reshape 成 (row-first) 后看每行步长
        t2 = table.reshape(R, C)
        print(f"  第0行前8个位置: {t2[0,:8].tolist()}")
        print(f"  第0列前8个位置: {t2[:8,0].tolist()}")
        print(f"  第1行第0个位置: {t2[1,0]}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    if which == "small":
        analyse("w_b", (2560, 32))
    else:
        analyse("w_z", (2560, 4096))