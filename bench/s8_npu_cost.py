"""S8-6：把 blob 里的 per-task 周期数导出为 NPU 层成本表，并与 S5 实测对齐。

产出 bench/npu_layer_cost.json：
  {model, blob, tasks: [{i, tile_w, spatial_m1, tiles, cycles}], total_cycles,
   npu_full_us(取自 S5 实测), derived_clock_ghz}

关键校验：sum(cycles) 应当 ≈ NPU 整图耗时 × 时钟，能对上就说明这份表是真成本。
"""
import json
import struct
import sys

sys.path.insert(0, ".")
from npuforge.blob import Blob
from npuforge.schedule.cost import CostModel

PATH = sys.argv[1] if len(sys.argv) > 1 else "bench/ir/resnet18_nf.blob"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "resnet18"
OUT = "bench/npu_layer_cost.json"

b = Blob.load(PATH)
inv = b.section(".text.DPUInvariants").data
pm = b.section(".perf.metrics").data
R = 304
n = len(inv) // R
u = lambda k, i: struct.unpack_from("<I", inv, k * R + 4 * i)[0]
cycles = [struct.unpack_from("<Q", pm, 16 + 8 * i)[0] for i in range((len(pm) - 16) // 8)]

tasks = [{"i": k, "tile_w": u(k, 17), "spatial_m1": u(k, 35),
          "tiles": u(k, 72), "cycles": cycles[k] if k < len(cycles) else None}
         for k in range(n)]

cm = CostModel.load()
full_us = cm.full_us(MODEL, "npu") if cm.has(MODEL) else float("inf")
total = sum(c for c in cycles if c and c < 10**9)
out = {"model": MODEL, "blob": PATH, "records": n, "metric_entries": len(cycles),
       "total_cycles": total, "npu_full_us_s5": full_us,
       "derived_clock_ghz": round(total / full_us / 1e3, 3) if full_us != float("inf") else None,
       "tasks": tasks}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)

print(f"{MODEL}: {n} 条不变量 / {len(cycles)} 条周期")
print(f"周期总和 {total:,}")
print(f"S5 实测 NPU 整图 {full_us:.1f} us → 反推时钟 {out['derived_clock_ghz']} GHz")
print("\n前 12 个任务：")
print("  i  tile_w  S-1  tiles   cycles")
for t in tasks[:12]:
    print(f"  {t['i']:2d} {t['tile_w']:7d} {t['spatial_m1']:4d} {t['tiles']:6d} {t['cycles']}")
print(f"\n已写 {OUT}")
