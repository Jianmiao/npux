"""S8-8：从 64 B DMA 描述符里抽 barrier 索引，重建依赖骨架。

描述符实测 64 B 定长（dmaTasks0 8576/64=134，dmaTasks1 7936/64=124），
offset 6/14/16..24 每一条都是 <50 的小整数 —— 即 barrier id，不是指针。
"""
import collections
import json
import struct
import sys

sys.path.insert(0, ".")
from npuforge.blob import Blob

b = Blob.load(sys.argv[1] if len(sys.argv) > 1 else "bench/ir/resnet18_nf.blob")
bc = b.section(".text.BarrierConfigs").data
bar = [struct.unpack_from("<6H", bc, i * 12) for i in range(len(bc) // 12)]
prod = {x[4]: x[2] for x in bar}
cons = {x[4]: x[3] for x in bar}

tasks, used = [], collections.Counter()
for nm in (".text.dmaTasks0", ".text.dmaTasks1"):
    d = b.section(nm).data
    n = len(d) // 64
    for i in range(n):
        u = struct.unpack_from("<32H", d, i * 64)
        ids = [u[j] for j in range(3, 13) if 0 < u[j] < 50]    # 0=空槽填充，排除
        used.update(ids)
        tasks.append({"eng": nm[-1], "i": i, "barriers": ids})

print(f"DMA 任务 {len(tasks)} 条，引用到的 barrier 数 {len(used)}/50")
print("被引用次数 top10:", used.most_common(10))
w = sorted(((prod.get(k, 0) + cons.get(k, 0), k) for k in used), reverse=True)[:8]
print("最宽的 8 个 barrier（生产者+消费者, id）:", w)
print("未被任何 DMA 任务引用的 barrier:", sorted(set(prod) - set(used)) or "无")
solo = sum(1 for t in tasks if len(t["barriers"]) == 1)
print(f"只挂 1 个 barrier 的任务 {solo}/{len(tasks)} = {solo/len(tasks)*100:.1f}%")

json.dump({"tasks": tasks, "barrier_ref": used.most_common()},
          open("bench/npu_dag.json", "w", encoding="utf-8"), indent=1)
print("已写 bench/npu_dag.json")
