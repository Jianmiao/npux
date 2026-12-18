"""解剖编译产物 blob：它到底是个什么东西、里面装了什么、权重和指令各占多少。

Intel VPU 的 blob 是一个 ELF 容器（不是自定义格式），所以能直接读段表：
  * .text / .shave 之类的段是可执行指令（DPU/SHAVE）
  * 名字里带 weights / const / data 的段是烧进去的权重
  * 网络名、层名会以字符串形式留在 .rodata 里，能看出编译器把图切成了哪些「网络」

用法：
    python bench/blob_lens.py artifacts\blobs\<key>\<seg>.blob
    python bench/blob_lens.py <blob> --strings
"""
import argparse
import struct
import sys
from collections import Counter
from pathlib import Path


def parse_elf(b):
    if b[:4] != b"\x7fELF":
        return None
    cls, enc = b[4], b[5]
    order = "<" if enc == 1 else ">"
    is64 = cls == 2
    if is64:
        e_shoff, = struct.unpack_from(order + "Q", b, 0x28)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(order + "HHH", b, 0x3A)
        sh_fmt, sh_size = order + "IIQQQQIIQQ", 64
    else:
        e_shoff, = struct.unpack_from(order + "I", b, 0x20)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(order + "HHH", b, 0x2E)
        sh_fmt, sh_size = order + "IIIIIIIIII", 40

    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + sh_size > len(b):
            break
        f = struct.unpack_from(sh_fmt, b, off)
        if is64:
            name, typ, flags, addr, offset, size, link, info, align, entsize = f
        else:
            name, typ, flags, addr, offset, size, link, info, align, entsize = f
        secs.append({"i": i, "name_off": name, "type": typ, "flags": flags,
                     "offset": offset, "size": size, "align": align, "entsize": entsize})

    shstr = secs[e_shstrndx] if e_shstrndx < len(secs) else None
    base = shstr["offset"] if shstr else 0
    end = base + (shstr["size"] if shstr else 0)

    def name_at(o):
        s = base + o
        if s >= end:
            return "?"
        e = b.find(b"\x00", s)
        return b[s:e].decode("latin1") if e > 0 else "?"

    for s in secs:
        s["name"] = name_at(s["name_off"])
    return {"is64": is64, "order": order, "secs": secs, "shstrndx": e_shstrndx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("blob")
    ap.add_argument("--strings", action="store_true")
    ap.add_argument("--max-str", type=int, default=60)
    args = ap.parse_args()

    p = Path(args.blob)
    b = p.read_bytes()
    print(f"{p.name}  {len(b)/2**20:.2f} MB")
    e = parse_elf(b)
    if not e:
        print("不是 ELF：前 16 字节", b[:16].hex())
        return

    print(f"ELF{'64' if e['is64'] else '32'}  {len(e['secs'])} 个段  字节序 {'LE' if e['order']=='<' else 'BE'}")
    tot = 0
    print(f"{'idx':>3} {'名字':<24} {'类型':>4} {'大小':>12} {'占比':>7}  {'偏移':>12}  对齐")
    for s in e["secs"]:
        if s["type"] == 0:  # SHT_NULL
            continue
        tot += s["size"]
        print(f"{s['i']:>3} {s['name']:<24} {s['type']:>4} {s['size']:>12,} "
              f"{s['size']/len(b)*100:6.1f}%  {s['offset']:>12,}  {s['align']}")
    print(f"段合计 {tot:,} / 文件 {len(b):,}  头部+段名表占 {(len(b)-tot)/2**20:.2f} MB")

    names = Counter(s["name"].split(".")[1] if "." in s["name"] else s["name"] for s in e["secs"] if s["type"])
    print("段名前缀统计：", dict(names))

    if args.strings:
        import re
        strs = re.findall(rb"[\x20-\x7e]{6,}", b)
        print(f"\n可打印字符串 {len(strs)} 条，前 {args.max_str} 条：")
        for s in strs[:args.max_str]:
            print("  ", s.decode("latin1")[:120])


if __name__ == "__main__":
    sys.exit(main())