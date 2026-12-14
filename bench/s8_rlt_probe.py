"""S8: 解 .rlt.text.* 的私有重定位语义（sh_link=0xFF20）。

思路：不看外部定义，直接从 blob 反推——
  1. 收集这几张表的 (offset, r_info_sym, r_info_type, addend)
  2. 看 r_info_sym 的取值范围落在哪张符号表里
  3. 把目标节的字节按 8 字节窗口铺开，看指针落点是否对齐、指向哪
"""
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")
from elftools.elf.elffile import ELFFile

PATH = sys.argv[1] if len(sys.argv) > 1 else "bench/ir/resnet18_nf.blob"
elf = ELFFile(open(PATH, "rb"))
secs = list(elf.iter_sections())

symtabs = {}
for s in secs:
    if s["sh_type"] == "SHT_SYMTAB":
        syms = list(s.iter_symbols())
        symtabs[s.name] = syms
        print(f"符号表 {s.name:22s} {len(syms):3d} 个: {[x.name for x in syms][:6]}")

print()
for s in secs:
    if s["sh_type"] != "SHT_RELA" or s["sh_link"] < len(secs):
        continue
    rels = list(s.iter_relocations())
    idxs = Counter(r["r_info_sym"] for r in rels)
    types = Counter(r["r_info_type"] for r in rels)
    addends = Counter(r["r_addend"] for r in rels)
    offs = [r["r_offset"] for r in rels]
    print(f"[私有] {s.name:26s} n={len(rels):4d} sym={dict(list(idxs.items())[:5])} "
          f"type={dict(types)} addend={dict(list(addends.items())[:5])}")
    print(f"        offset: min={min(offs)} max={max(offs)} "
          f"对齐8={sum(1 for o in offs if o % 8 == 0)}/{len(offs)}")

# 单独看 DPUInvariants：指针落点的周期
tgt = [s for s in secs if s.name == ".text.DPUInvariants"][0]
rlt = [s for s in secs if s.name == ".rlt.text.DPUInvariants"][0]
offs = sorted(r["r_offset"] for r in rlt.iter_relocations())
gaps = Counter(b - a for a, b in zip(offs, offs[1:]))
print("\nDPUInvariants 相邻重定位间距 top:", gaps.most_common(6))
data = tgt.data()
print("前 64 字节:", data[:64].hex(" "))
for o in offs[:4]:
    print(f"  @{o:5d} 窗口:", data[max(0, o - 8):o + 16].hex(" "))
