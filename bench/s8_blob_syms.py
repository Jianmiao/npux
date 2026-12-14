"""S8-2：blob 符号表与元数据拆解。

`.symtab.input/.output/.buffers/.tasks` 是加载期重定位的锚点：UMD 就是靠这些符号
把 `.rlt.*` 里的重定位项指向真实显存地址。看懂这些表，就能自己摆内存、自己当 loader。
"""
import sys

from elftools.elf.elffile import ELFFile

path = sys.argv[1] if len(sys.argv) > 1 else "bench/ir/resnet18_nf.blob"
elf = ELFFile(open(path, "rb"))

for s in elf.iter_sections():
    if s["sh_type"] != "SHT_SYMTAB":
        continue
    print(f"\n=== {s.name} ({s.num_symbols()} symbols) ===")
    for i, sym in enumerate(s.iter_symbols()):
        if i == 0:
            continue
        print(f"  [{i:3d}] {sym.name:28s} value=0x{sym['st_value']:08x} "
              f"size={sym['st_size']:7d} shndx={sym['st_shndx']}")

# 重定位：看前几项指向哪个符号
for s in elf.iter_sections():
    if s["sh_type"] != "SHT_RELA":
        continue
    rs = elf.get_section(s["sh_link"])          # 符号表
    syms = list(rs.iter_symbols())
    ents = list(s.iter_relocations())[:6]
    print(f"\n=== {s.name} ({s.num_relocations()} relocs) -> {rs.name} ===")
    for r in ents:
        idx = r["r_info_sym"]
        nm = syms[idx].name if idx < len(syms) else "?"
        print(f"  off=0x{r['r_offset']:06x} type={r['r_info_type']} sym={idx}({nm}) "
              f"addend={r['r_addend']}")
    break
