"""读编译器自己的元数据：blob 的 .metadata 里有没有张量偏移表。

如果 metadata 直接记录了 tensor → 偏移/步长，那 packer 根本不用猜公式。
"""
import re
import struct
import sys


def secs(blob):
    shoff = struct.unpack_from("<Q", blob, 0x28)[0]
    es = struct.unpack_from("<H", blob, 0x3A)[0]
    n = struct.unpack_from("<H", blob, 0x3C)[0]
    si = struct.unpack_from("<H", blob, 0x3E)[0]
    S = []
    for i in range(n):
        o = shoff + i * es
        ni, ty, fl, ad, off, sz = struct.unpack_from("<IIQQQQ", blob, o)
        S.append([ni, off, sz, ""])
    so = S[si][1]
    for s in S:
        e = blob.find(b"\x00", so + s[0])
        s[3] = blob[so + s[0]:e].decode(errors="replace")
    return S


def main(path):
    blob = open(path, "rb").read()
    print(f"{path}  {len(blob)} B\n")
    S = secs(blob)
    for s in S:
        print(f"  {s[3]:<28} off={s[1]:<12} size={s[2]}")

    meta = next((s for s in S if "metadata" in s[3]), None)
    if not meta:
        print("无 .metadata")
        return
    o, sz = meta[1], meta[2]
    m = blob[o:o + sz]
    print(f"\n=== .metadata {sz} B ===")
    head = m[:512]
    for i in range(0, len(head), 32):
        chunk = head[i:i + 32]
        hx = " ".join(f"{b:02x}" for b in chunk)
        asc = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        print(f"{i:04x}  {hx:<96}  {asc}")

    print("\n=== ASCII 字符串 ===")
    for s in sorted(set(re.findall(rb"[ -~]{5,}", m))):
        print("  ", s.decode(errors="replace")[:120])

    print("\n=== 关键常量出现次数 ===")
    for val in (21356672, 20971520, 40960, 2560, 4096, 10485760, 2640, 528):
        for w, fmt in ((4, "<I"), (8, "<Q")):
            if val >= 2 ** (8 * w):
                continue
            pat = struct.pack(fmt, val)
            n = m.count(pat)
            if n:
                pos = [mm.start() for mm in re.finditer(re.escape(pat), m)][:6]
                print(f"  {val} as u{8*w}×{w}: {n} 次 @ {pos}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else r"H:\npuforge_w9\dec_prefix_L0_f32.blob")