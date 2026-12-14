"""不猜进位条件了：直接用模板 blob 里已有的真实权重，把置换"对"出来。

思路：
    模型给出预测位置 P = base + 2560c + slot(r) + A(c)，真值只可能在 P 或 P-256。
    模板 blob 的 ConstIO 里放的就是 layer0 的真实权重，逐元素比对即可定夺。
    如果两种候选能覆盖 ~100%，置换就学完了，packer 直接照抄。
"""
import struct
import sys

import numpy as np

TEMPLATE = r"H:\npuforge_w9\dec_prefix_L0_f32.blob"
GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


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


def main():
    import onnx
    sys.path.insert(0, r"E:\Intel NPU推理后端自建")
    from npuforge import gguf_weights as gw
    from npuforge.formats import gguf_fmt

    blob = open(TEMPLATE, "rb").read()
    o, s = sec_range(blob, ".data.ConstIO")
    C16 = np.frombuffer(blob[o:o + s], np.uint16)
    base = 21356672 - 0  # (0,0) 在段内的位置，前面探针实测

    target = "w_z"
    m0 = onnx.load(r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode\dec_prefix_L0.onnx",
                   load_external_data=False)
    dims = {i.name: (list(i.dims), onnx.helper.tensor_dtype_to_np_dtype(i.data_type))
            for i in m0.graph.initializer if i.name in gw.LINEAR_PREFIX}
    g = gguf_fmt.GGUFFile(GGUF)
    a = gw._hf_layout(g, gw.LINEAR_PREFIX[target], 0)
    if gw.LINEAR_PREFIX[target] in gw.MINUS_ONE:
        a = a - 1.0
    W = gw._fit(a, dims[target][0], dims[target][1]).astype(np.float32)
    g.close()

    Wf16 = W.astype(np.float16).view(np.uint16)
    R, Cn = W.shape
    print(f"{target} {R}x{Cn}，模板段 {s/2**20:.1f} MB")

    rr = np.arange(R)[:, None]
    cc = np.arange(Cn)[None, :]
    P = base + 2560 * cc + (80 * cc) % 256 + slot(0)  # 占位，下面按行加
    sl = np.array([slot(r) for r in range(R)], dtype=np.int64)[:, None]
    P = base + 2560 * cc + (80 * cc) % 256 + sl

    flat = Wf16.ravel()
    P_flat = P.ravel()
    n = flat.size
    cand = [0, -256, 256, -528, 528, -512, 512, 272]
    covered = np.zeros(n, dtype=bool)
    for d in cand:
        idx = np.clip(P_flat + d, 0, C16.size - 1)
        hit = C16[idx] == flat
        new = hit & ~covered
        covered |= hit
        print(f"  偏移 {d:>+5}: 新增命中 {new.sum():>9}  累计覆盖 {covered.mean()*100:.3f}%")
    print(f"\n候选集覆盖 {covered.sum()} / {n}  ({covered.mean()*100:.4f}%)")
    left = np.flatnonzero(~covered)
    if left.size:
        print(f"剩余 {left.size} 个，前 5:")
        for i in left[:5]:
            r, c = divmod(int(i), Cn)
            print(f"  (r={r}, c={c})")


if __name__ == "__main__":
    main()