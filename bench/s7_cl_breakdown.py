"""S7-2：resnet18 逐算子耗时分解（自研 kernel 路径）。

回答一个问题：76ms 里有多少是 kernel、多少是 alloc/主机来回。
"""
import collections
import json
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_ops import ClExecutor
from npuforge.frontend.onnx_frontend import OnnxFrontend

NAME = sys.argv[1] if len(sys.argv) > 1 else "resnet18"

graph = OnnxFrontend().load(rf"models\{NAME}.onnx")
x = np.random.RandomState(0).randn(*graph.shape_of(graph.inputs[0].name)).astype(np.float32)
ex = ClExecutor(graph)

# 预热一次（program 编译 + 权重上传）
ex.run({graph.inputs[0].name: x})

per_type = collections.defaultdict(float)
per_op = []
for op in graph.ops:
    t0 = time.perf_counter()
    env = {graph.inputs[0].name: x}
    # 单算子拿不到上游数据时不具代表性，这里改为整体跑、按 op 计时
for _ in range(3):
    env = {graph.inputs[0].name: x}
    for op in graph.ops:
        t0 = time.perf_counter()
        env[op.outputs[0]] = ex._call(op, env)
        dt = (time.perf_counter() - t0) * 1e6
        per_type[op.type] += dt
        per_op.append((dt, op.type, op.name, graph.shape_of(op.outputs[0])))

total = sum(per_type.values()) / 3
print(f"total(3 次均值) {total/1000:.2f} ms")
for k, v in sorted(per_type.items(), key=lambda kv: -kv[1]):
    print(f"  {k:20s} {v/3:9.1f} us  {100*v/sum(per_type.values()):5.1f}%")

print("\nTop 10 单算子：")
per_op.sort(key=lambda r: -r[0])
for dt, t, n, s in per_op[:10]:
    print(f"  {dt:9.1f} us  {t:8s} {str(s):24s} {n}")

with open(r"bench\s7_cl_breakdown.json", "w", encoding="utf-8") as f:
    json.dump({
        "model": NAME,
        "total_us": round(total, 1),
        "per_type_us": {k: round(v / 3, 1) for k, v in per_type.items()},
        "top_ops": [{"us": round(d, 1), "type": t, "name": n, "shape": list(s)}
                    for d, t, n, s in per_op[:20]],
    }, f, ensure_ascii=False, indent=2)
ex.close()
