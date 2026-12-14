"""S8-1：blob（ELF64）结构解析。

我们一直在"生产" blob，但没打开看过。目标是把 NPU 侧的 blob 从黑盒变成可读对象：
section 布局、note 元数据、符号、DPU 段的入口地址与大小。看得懂之后才有下一步
——按 descriptor 自己摆内存、按段做 profile、乃至自己当 loader。

用法：python bench/s8_blob_dump.py <path.blob>
"""
import sys

from elftools.elf.elffile import ELFFile

path = sys.argv[1] if len(sys.argv) > 1 else "bench/ir/resnet18_nf.blob"

with open(path, "rb") as f:
    data = f.read()
print(f"file: {path}  size={len(data)} bytes  magic={data[:4]!r}")
elf = ELFFile(open(path, "rb"))
print(f"class={elf.elfclass}  type={elf.header.e_type}  machine={elf.header.e_machine}  "
      f"entry=0x{elf.header.e_entry:x}")

print("\n--- sections ---")
for s in elf.iter_sections():
    print(f"  {s.name:24s} type={s['sh_type']} addr=0x{s['sh_addr']:08x} "
          f"off=0x{s['sh_offset']:06x} size={s['sh_size']:7d} flags=0x{s['sh_flags']:x}")

print("\n--- segments ---")
for seg in elf.iter_segments():
    print(f"  {seg['p_type']:12s} off=0x{seg['p_offset']:06x} vaddr=0x{seg['p_vaddr']:08x} "
          f"filesz={seg['p_filesz']:7d} memsz={seg['p_memsz']:7d} flags={seg['p_flags']}")

# note section 往往是元数据（nnvm / metadata）
for s in elf.iter_sections():
    if s['sh_type'] == "SHT_NOTE":
        print(f"\n--- notes in {s.name} ---")
        try:
            for n in s.iter_notes():
                name = n["n_name"]
                desc = n["n_desc"]
                if isinstance(desc, int):
                    print(f"  name={name!r} type={n['n_type']} desc(int)={desc}")
                else:
                    print(f"  name={name!r} type={n['n_type']} desc_len={len(desc)} "
                          f"head={bytes(desc)[:16].hex()}")
        except Exception as e:
            print("  note 解析失败:", e)
