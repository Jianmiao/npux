"""S8-5：把 92 条 DPUInvariant（304 B）按字段铺成表，找出结构。

判定逻辑：
  · 常量字段 → 全局配置（tile/对齐/标志位）
  · 每记录不同 → 每层参数（shape/stride/地址）
  · 值域 1..4096 的 u32 → 疑似维度
"""
import struct
import sys

sys.path.insert(0, ".")
from npuforge.blob import Blob

b = Blob.load(sys.argv[1] if len(sys.argv) > 1 else "bench/ir/resnet18_nf.blob")
inv = b.section(".text.DPUInvariants").data
var = b.section(".text.DPUVariants").data
pm = b.section(".perf.metrics").data
REC, VN = 304, 64
n = len(inv) // REC
cols = [[struct.unpack_from("<I", inv, k * REC + 4 * i)[0] for k in range(n)]
        for i in range(REC // 4)]

const, varying = [], []
for i, c in enumerate(cols):
    (const if len(set(c)) == 1 else varying).append(i)
print(f"记录 {n} 条 × {REC} B；常量字段 {len(const)} 个，变化字段 {len(varying)} 个")

# u64 视角也看一下（有些字段是 64 位地址/位域）
cols64 = [[struct.unpack_from("<Q", inv, k * REC + 8 * i)[0] for k in range(n)]
          for i in range(REC // 8)]

print("\n候选维度字段（u32，值域 2..4096，且每条都非零或少数为零）：")
for i in varying:
    c = cols[i]
    nz = [v for v in c if v]
    if nz and max(nz) <= 4096 and min(nz) >= 2:
        print(f"  u32[{i:2d}] off={4*i:3d} 取值 {sorted(set(c))[:8]}")

print("\n打印前 12 条记录的关键变化字段：")
key = [i for i in varying if 0 < max(cols[i]) <= 0xFFFF][:12]
print("  rec " + " ".join(f"u{i:<4d}" for i in key))
for k in range(min(12, n)):
    print(f"  {k:3d} " + " ".join(f"{cols[i][k]:<5d}" for i in key))

print("\nperf.metrics 尾部:", [struct.unpack_from("<Q", pm, 16 + 8 * i)[0]
                            for i in range(min(8, (len(pm) - 16) // 8))])
print("variants 条数:", len(var) // VN)
