"""解码 .metadata 里的张量描述符结构。"""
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
    meta = next(s for s in secs(blob) if "metadata" in s[3])
    m = blob[meta[1]:meta[1] + meta[2]]

    for lo, hi in [(0x240, 0x2e0), (0x1000, 0x10a0)]:
        print(f"=== .metadata[{lo:#x}..{hi:#x}] 按 u64 解 ===")
        for i in range(lo, hi, 8):
            v = struct.unpack_from("<Q", m, i)[0]
            mark = ""
            if 0 < v < 2 ** 32:
                for cand in (4096, 2560, 40960, 10485760, 21356672, 2640, 528, 128):
                    if v == cand:
                        mark = f"  <== {cand}"
            print(f"  +{i:#06x}  {v:<14}{mark}")
        print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else r"H:\npuforge_w9\dec_prefix_L0_f32.blob")