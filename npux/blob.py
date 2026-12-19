"""S8：blob（可重定位 ELF64）解析与加载模型。

我们一直在产 blob，但把它当黑盒交给 UMD。打开看之后，结构是标准的可重定位 ELF：

    .data.ConstIO       权重（PROGBITS，几十 MB）
    .data.BuffersIO     激活（NOBITS，只占地址空间）
    .text.dmaTasks0/1   DMA 任务指令
    .text.DPUInvariants / .text.DPUVariants   DPU 描述符表
    .text.BarrierConfigs / .text.MappedInference  任务图与同步
    .symtab.input/.output   外部张量（UNDEF，由运行时给地址）
    .symtab.buffers/.tasks  指向各 section 的锚点符号
    .rlt.*              RELA 重定位：加载期把符号地址写进指令/描述符

所以「直接驱动」不需要逆向机器码，只需要按 ELF 语义把重定位应用一遍：
分配 BufferSection/ConstSection/IO，按 RELA 把地址填进去，然后把整块交给驱动执行。
这个模块就是干这件事的：只解析 + 规划地址 + 应用重定位，不碰驱动调用。
"""
from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field

from elftools.elf.elffile import ELFFile


@dataclass
class Section:
    name: str
    sh_type: str
    flags: int
    size: int
    offset: int
    data: bytes = b""
    addr: int = 0          # 加载期分配的地址

    @property
    def is_bss(self):
        return self.sh_type == "SHT_NOBITS"


@dataclass
class Sym:
    name: str
    value: int
    size: int
    shndx: object
    table: str = ""
    addr: int = 0


@dataclass
class Reloc:
    where: str             # 所在 section 名
    offset: int
    rtype: int
    sym: str
    addend: int


@dataclass
class Blob:
    path: str
    sections: list = field(default_factory=list)
    symbols: list = field(default_factory=list)
    relocs: list = field(default_factory=list)

    # ---------- 读取 ----------
    @classmethod
    def load(cls, path: str) -> "Blob":
        self = cls(path=path)
        with open(path, "rb") as fp:
            raw = fp.read()
        elf = ELFFile(io.BytesIO(raw))
        secs = list(elf.iter_sections())     # 保留 SymbolTableSection 的具体类型
        for s in secs:
            data = b""
            if s["sh_type"] not in ("SHT_NOBITS", "SHT_NULL"):
                try:
                    data = s.data()
                except Exception:
                    data = b""
            self.sections.append(Section(
                name=s.name, sh_type=s["sh_type"], flags=int(s["sh_flags"]),
                size=int(s["sh_size"]), offset=int(s["sh_offset"]), data=data))

        for s in secs:
            if s["sh_type"] != "SHT_SYMTAB":
                continue
            for sym in s.iter_symbols():
                if not sym.name:
                    continue
                self.symbols.append(Sym(name=sym.name, value=int(sym["st_value"]),
                                        size=int(sym["st_size"]),
                                        shndx=sym["st_shndx"], table=s.name))

        for s in secs:
            if s["sh_type"] != "SHT_RELA":
                continue
            target = secs[s["sh_info"]].name if s["sh_info"] else "?"
            # .rlt.text.* 这几张表的 sh_link 是 65312（0xFF20），不是节索引而是格式私有标记，
            # 它们指向 dmaTasks/DPUInvariants 里的「段内符号」。这类重定位先按节锚点记下来，
            # 语义留给下一步对着 vpux_elf 的定义解。
            if s["sh_link"] < len(secs):
                syms = list(secs[s["sh_link"]].iter_symbols())
            else:
                # sh_link = 0xFF20 (SHN_LOOS)：格式私有标记，不是节索引。
                # 反推结论：符号索引落在「各 symtab 按节序拼接」的合并表里，0 号为 null。
                syms = [None] + list(self.symbols)
            for r in s.iter_relocations():
                idx = r["r_info_sym"]
                if idx < len(syms) and syms[idx] is not None:
                    nm = syms[idx].name
                else:
                    nm = "<null>"
                self.relocs.append(Reloc(where=target, offset=int(r["r_offset"]),
                                         rtype=int(r["r_info_type"]), sym=nm,
                                         addend=int(r["r_addend"])))
        return self

    # ---------- 视图 ----------
    def section(self, name: str) -> Section:
        for s in self.sections:
            if s.name == name:
                return s
        raise KeyError(name)

    def undef_symbols(self):
        return [s for s in self.symbols if s.shndx == "SHN_UNDEF"]

    def footprint(self) -> dict:
        """加载一份需要多少内存：常量 / 激活 / 外部 IO。"""
        const = sum(s.size for s in self.sections
                    if s.name.startswith(".data.Const") or s.name.startswith(".text"))
        act = sum(s.size for s in self.sections if s.name.startswith(".data.Buffers"))
        io_bytes = sum(s.size for s in self.undef_symbols())
        return {"const_and_text": const, "activations": act, "io": io_bytes,
                "total": const + act + io_bytes}

    def describe(self) -> str:
        fp = self.footprint()
        lines = [f"blob {self.path}",
                 f"  sections={len(self.sections)} symbols={len(self.symbols)} "
                 f"relocs={len(self.relocs)}",
                 f"  常量+代码 {fp['const_and_text']/1e6:.2f} MB / "
                 f"激活 {fp['activations']/1e3:.1f} KB / 外部 IO {fp['io']/1e3:.1f} KB"]
        for s in self.undef_symbols():
            lines.append(f"  外部张量 {s.name}  {s.size/1e3:.1f} KB  (表 {s.table})")
        return "\n".join(lines)

    # ---------- 地址规划 + 重定位 ----------
    def layout(self, base_const=0x1000_0000, base_act=0x2000_0000,
               base_io=0x3000_0000, align=4096) -> dict:
        """给每个 section / 外部张量分配虚拟地址，返回 {名字: 地址}。"""
        def up(x):
            return (x + align - 1) // align * align

        cur_c, cur_a, cur_i = base_const, base_act, base_io
        for s in self.sections:
            if s.sh_type in ("SHT_NULL", "SHT_SYMTAB", "SHT_STRTAB",
                             "SHT_RELA", "SHT_NOTE"):
                continue
            if s.name.startswith(".data.Buffers"):
                s.addr = cur_a
                cur_a = up(cur_a + s.size)
            elif s.name.startswith(".data.Const") or s.name.startswith(".text"):
                s.addr = cur_c
                cur_c = up(cur_c + s.size)

        ext = {}
        for sym in self.undef_symbols():
            ext[sym.name] = cur_i
            cur_i = up(cur_i + sym.size)
            sym.addr = ext[sym.name]
        return {"end_const": cur_c, "end_act": cur_a, "end_io": cur_i}

    def _sym_addr(self, name: str, ext: dict) -> int:
        if name in ext:
            return ext[name]
        for s in self.sections:
            if s.name.startswith(".symtab"):
                continue
        # 锚点符号：sym_bufferSection / sym_constSection / sym_dmaSection0 ...
        anchor = {
            "sym_bufferSection": ".data.BuffersIO",
            "sym_constSection": ".data.ConstIO",
            "sym_dmaSection0": ".text.dmaTasks0",
            "sym_dmaSection1": ".text.dmaTasks1",
            "sym_barrierSection": ".text.BarrierConfigs",
            "sym_inVariantsSection": ".text.DPUInvariants",
            "sym_variantsSection": ".text.DPUVariants",
            "MappedInference_entry": ".text.MappedInference",
        }
        if name in anchor:
            return self.section(anchor[name]).addr
        for s in self.symbols:
            if s.name == name and s.addr:
                return s.addr
        return 0

    # rtype 宽度（vpux_elf 私有编号；已对一个 64B 变体记录验证偏移分布）
    _WIDTH = {0: 8, 1: 4, 3: 4, 4: 2, 5: 2, 6: 1, 7: 1}
    _SHIFT = {0: 0, 1: 0, 3: 0, 4: 0, 5: 16, 6: 0, 7: 8}

    def _write(self, buf, off: int, rtype: int, val: int) -> bool:
        w = self._WIDTH.get(rtype, 8)
        shift = self._SHIFT.get(rtype, 0)
        if off + w > len(buf):
            return False
        fmt = {8: "<Q", 4: "<I", 2: "<H", 1: "<B"}[w]
        if shift:                      # 高半字：先读旧值再合并
            old = struct.unpack_from(fmt, buf, off)[0]
            mask = ((1 << (w * 8)) - 1) ^ (((1 << w * 8) - 1) << shift & ((1 << w * 8) - 1))
            val = (old & mask) | ((val >> shift) & ((1 << w * 8) - 1))
        else:
            val &= (1 << (w * 8)) - 1
        struct.pack_into(fmt, buf, off, val)
        return True

    def apply_relocations(self, ext: dict) -> dict:
        """把 RELA 应用到 section 内容上，返回 {section: bytearray}。

        rtype 0 在我们这几个 blob 里都是 64 位绝对地址写入（R_X86_64_64 语义），
        addend 作为偏置。写不进去的（比如目标 section 是 NOBITS）跳过并计数。
        """
        images = {s.name: bytearray(s.data) for s in self.sections if s.data}
        applied, skipped = 0, 0
        for r in self.relocs:
            buf = images.get(r.where)
            if buf is None:
                skipped += 1
                continue
            val = (0 if r.sym == "<null>" else self._sym_addr(r.sym, ext)) + r.addend
            ok = self._write(buf, r.offset, r.rtype, val)
            if ok:
                applied += 1
            else:
                skipped += 1
        return {"images": images, "applied": applied, "skipped": skipped}
