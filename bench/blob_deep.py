"""再往深一层：把 blob 里的符号表、重定位表、DMA 任务描述符、metadata 结构抠出来。

    python bench/blob_deep.py artifacts\blobs\_probe\mid.blob
    python bench/blob_deep.py <blob> --syms --rel --dma --meta

和 blob_lens.py 的分工：lens 只看段表（有哪些段、各占多少），deep 看段里的字节怎么排。
不解机器码（.text.DPU* 里的 VLIW 指令是 Intel 私有编码），只解结构性的东西。
"""
import argparse
import struct
import sys
from pathlib import Path

SHT_REL, SHT_RELA, SHT_SYMTAB, SHT_NOBITS, SHT_STRTAB, SHT_PROGBITS = 9, 4, 2, 8, 3, 1


def sections(b):
    e_shoff, = struct.unpack_from("<Q", b, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name, typ, flags, addr, offset, size, link, info, align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", b, off)
        secs.append({"i": i, "name_off": name, "type": typ, "flags": flags, "addr": addr,
                     "off": offset, "size": size, "link": link, "info": info,
                     "align": align, "entsize": entsize})
    base = secs[e_shstrndx]["off"]

    def nm(o):
        s = base + o
        e = b.find(b"\x00", s)
        return b[s:e].decode("latin1")

    for s in secs:
        s["name"] = nm(s["name_off"])
        s["data"] = b"" if s["type"] == SHT_NOBITS else b[s["off"]:s["off"] + s["size"]]
    return secs


def show_strtabs(secs):
    for s in secs:
        if s["type"] != SHT_STRTAB:
            continue
        names = [x.decode("latin1") for x in s["data"].split(b"\x00") if x]
        print(f"\n[{s['name']}] {len(names)} 个名字")
        print("  ", names[:40])


def show_symtabs(secs):
    """符号表条目 24 字节：{st_name u32, st_info u8, st_other u8, st_shndx u16, st_value u64, st_size u64}"""
    for s in secs:
        if s["type"] != SHT_SYMTAB:
            continue
        data = s["data"]
        n = len(data) // 24
        print(f"\n[{s['name']}] {n} 条 × 24B")
        for i in range(n):
            name, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", data, i * 24)
            print(f"   #{i} name={name:<4} info=0x{info:02x} shndx={shndx:<3} value={value:#x} size={size}")


def show_rels(secs):
    """重定位条目 24 字节：{r_offset u64, r_info u64, r_addend u64}"""
    for s in secs:
        if s["type"] not in (SHT_REL, SHT_RELA):
            continue
        data = s["data"]
        n = len(data) // 24 if len(data) % 24 == 0 else len(data) // 16
        ent = 24 if len(data) % 24 == 0 else 16
        print(f"\n[{s['name']}] {n} 条 × {ent}B  (目标段 #{s['info']})")
        for i in range(min(n, 24)):
            if ent == 24:
                off, info, addend = struct.unpack_from("<QQQ", data, i * 24)
                print(f"   #{i} off={off:#08x} info=0x{info:x} sym={info >> 32} type={info & 0xffffffff} addend={addend:#x}")
            else:
                off, info = struct.unpack_from("<QQ", data, i * 16)
                print(f"   #{i} off={off:#08x} info=0x{info:x} sym={info >> 32} type={info & 0xffffffff}")


def show_dma(secs, stride=32, limit=24):
    """DMA 任务段：按固定 stride 切片，把每个 8 字节当 u64 打出来看排布。"""
    for s in secs:
        if not s["name"].startswith(".text.dmaTasks"):
            continue
        data = s["data"]
        n8 = len(data) // 8
        print(f"\n[{s['name']}] {len(data)}B = {n8} 个 u64" + (f" = {len(data)//stride} × {stride}B" if len(data) % stride == 0 else ""))
        for i in range(min(len(data) // stride, limit)):
            row = struct.unpack_from("<" + "Q" * (stride // 8), data, i * stride)
            print(f"   #{i:>2} " + " ".join(f"{v:#018x}" for v in row))


def pb_walk(buf, depth=0, path="", max_depth=6, out=None, stats=None):
    """无 schema 的 protobuf 遍历：只认 tag/wiretype，把嵌套结构和字符串打出来。"""
    if stats is None:
        stats = {"msgs": 0, "fields": {}, "strings": []}
    out = out if out is not None else []
    i, n = 0, len(buf)
    while i < n:
        try:
            key, i = _varint(buf, i)
        except ValueError:
            return stats
        fn, wt = key >> 3, key & 7
        if fn == 0 or fn > 4096:
            return stats
        if wt == 0:
            try:
                v, i = _varint(buf, i)
            except ValueError:
                return stats
            stats["fields"].setdefault((depth, fn, "varint"), 0)
            stats["fields"][(depth, fn, "varint")] += 1
        elif wt == 1:
            i += 8
        elif wt == 5:
            i += 4
        elif wt == 2:
            try:
                ln, i = _varint(buf, i)
            except ValueError:
                return stats
            if i + ln > n:
                return stats
            payload = buf[i:i + ln]
            i += ln
            stats["fields"].setdefault((depth, fn, "bytes"), 0)
            stats["fields"][(depth, fn, "bytes")] += 1
            txt = _text(payload)
            if txt and len(txt) >= 2:
                stats["strings"].append((depth, fn, txt))
            elif depth + 1 < max_depth and _looks_pb(payload):
                stats["msgs"] += 1
                pb_walk(payload, depth + 1, f"{path}.{fn}", max_depth, out, stats)
        else:
            return stats
    return stats


def _varint(b, i):
    r = s = 0
    while True:
        if i >= len(b):
            raise ValueError
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        if not c & 0x80:
            return r, i
        s += 7
        if s > 63:
            raise ValueError


def _text(b):
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    if t.isprintable() and len(t) >= 2:
        return t
    return ""


def _looks_pb(b):
    if not b:
        return False
    try:
        key, i = _varint(b, 0)
    except ValueError:
        return False
    fn, wt = key >> 3, key & 7
    return 0 < fn <= 512 and wt in (0, 1, 2, 5)


def show_meta(secs, raw=0):
    for s in secs:
        if "metadata" not in s["name"]:
            continue
        data = s["data"]
        print(f"\n[{s['name']}] {len(data)}B")
        print("  头 64 字节:", data[:64].hex(" "))
        print("  头部按 u32 读：", struct.unpack_from("<8I", data, 0))
        print("  头部按 u64 读：", [hex(v) for v in struct.unpack_from("<4Q", data, 0)])
        if raw:
            print(f"\n  --- 前 {raw} 字节 ---")
            for o in range(0, min(raw, len(data)), 16):
                chunk = data[o:o + 16]
                asc = "".join(chr(c) if 32 <= c < 127 else "." for c in chunk)
                print(f"  {o:06x}  {chunk.hex(' '):<47}  {asc}")
        offs = []
        for i in range(len(data) - 3):
            if data[i:i + 4] == b"/Con" or data[i:i + 4] == b"y/si":
                offs.append((i, data[i:i + 16].split(b"\x00")[0].decode("latin1")))
        print("  字符串位置：", offs[:8])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("blob")
    ap.add_argument("--syms", action="store_true")
    ap.add_argument("--rel", action="store_true")
    ap.add_argument("--dma", action="store_true")
    ap.add_argument("--meta", action="store_true")
    ap.add_argument("--strtab", action="store_true")
    ap.add_argument("--raw", type=int, default=0, help="metadata 头 dump 多少字节")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    b = Path(args.blob).read_bytes()
    secs = sections(b)
    print(f"{Path(args.blob).name}  {len(b)/2**20:.2f} MB  {len(secs)} 段")
    if args.all or args.strtab:
        show_strtabs(secs)
    if args.all or args.syms:
        show_symtabs(secs)
    if args.all or args.rel:
        show_rels(secs)
    if args.all or args.dma:
        show_dma(secs)
    if args.all or args.meta:
        show_meta(secs, args.raw)


if __name__ == "__main__":
    main()
