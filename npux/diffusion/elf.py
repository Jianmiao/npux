"""最小可用的 ELF64 读写：给 blob 反向工程与\"同拓扑免编译\"共用。

为什么要单独一个模块：ConstIO packer 需要回写段，B 路线（自造执行流）需要读
段表、符号表、重定位表；这些都用同一套视图，避免每个探针脚本各写一遍。

已核对的事实（vcl 8.4 / npu 3720 产出的 blob）：
    * 标准 ELF64 little-endian，e_shoff 在 0x28，e_shentsize/e_shnum/e_shstrndx 在 0x3A；
    * section header 64 B：name u32, type u32, flags u64, addr u64, offset u64,
      size u64, link u32, info u32, addralign u64, entsize u64；
    * `.data.ConstIO` 是 PROGBITS，可原位改；`.data.BuffersIO` 是 NOBITS（size>0 但
      offset 处没有数据），**不要**去读它的内容；
    * 符号表 `.symtab.*` 的字符串表是 `.symstrtab`（不是 `.strtab`，`.strtab` 是
      section 名表）。用错会得到乱码名字。
"""

from __future__ import annotations

import struct

SHT_SYMTAB = 2
SHT_NOBITS = 8


class Section:
    __slots__ = ("index", "name", "type", "flags", "addr", "offset", "size",
                 "link", "info", "addralign", "entsize", "hdr_offset")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    def __repr__(self):
        return f"<Section {self.name} off={self.offset} size={self.size}>"


class Elf:
    """blob 的只读视图 + 原位改写入口。"""

    def __init__(self, blob: bytes):
        self.blob = blob
        if blob[:4] != b"\x7fELF":
            raise ValueError("不是 ELF")
        self.e_shoff, = struct.unpack_from("<Q", blob, 0x28)
        self.e_shentsize, self.e_shnum, self.e_shstrndx = struct.unpack_from("<HHH", blob, 0x3A)
        self.sections: list[Section] = []
        for i in range(self.e_shnum):
            p = self.e_shoff + i * self.e_shentsize
            (no, typ, flags, addr, off, size,
             link, info, align, ent) = struct.unpack_from("<IIQQQQIIQQ", blob, p)
            self.sections.append(Section(index=i, name="", type=typ, flags=flags, addr=addr,
                                         offset=off, size=size, link=link, info=info,
                                         addralign=align, entsize=ent, hdr_offset=p))
        names = self._raw(self.e_shstrndx)
        for s in self.sections:
            # 名字表自己的 sh_name 通常为 0
            end = names.find(b"\x00", self._name_off(s))
            s.name = names[self._name_off(s):end].decode("utf8", "replace")
        self.by_name = {s.name: s for s in self.sections}

    # ---- 原始读取
    def _name_off(self, s: Section) -> int:
        no, = struct.unpack_from("<I", self.blob, s.hdr_offset)
        return no

    def _raw(self, idx: int) -> bytes:
        s = self.sections[idx]
        return self.blob[s.offset:s.offset + s.size]

    def section(self, name: str) -> Section:
        return self.by_name[name]

    def data(self, name: str) -> bytes:
        s = self.by_name[name]
        if s.type == SHT_NOBITS:
            raise ValueError(f"{name} 是 NOBITS，没有实体数据")
        return self.blob[s.offset:s.offset + s.size]

    def patch(self, name: str, data: bytes) -> bytes:
        """原位替换段内容；长度必须一致（不搬迁，不改段表）。"""
        s = self.by_name[name]
        if len(data) != s.size:
            raise ValueError(f"{name} 长度不符：原 {s.size}，新 {len(data)}")
        out = bytearray(self.blob)
        out[s.offset:s.offset + s.size] = data
        return bytes(out)

    # ---- 符号表
    def symbols(self, symtab_name: str) -> list[tuple[str, int, int, int]]:
        """[(name, value, size, shndx)]；字符串表取 sh_link 指向的段。"""
        s = self.by_name[symtab_name]
        sym = self.blob[s.offset:s.offset + s.size]
        st = self._raw(s.link)
        out = []
        for i in range(len(sym) // 24):
            nameoff, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", sym, i * 24)
            end = st.find(b"\x00", nameoff)
            out.append((st[nameoff:end].decode("utf8", "replace"), value, size, shndx))
        return out

    def summary(self) -> list[str]:
        lines = []
        for s in self.sections:
            tag = "NOBITS" if s.type == SHT_NOBITS else ""
            lines.append(f"{s.index:2d} {s.name:30s} off={s.offset:<9d} size={s.size:<9d} {tag}")
        return lines