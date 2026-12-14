"""S7-5：resnet18 逐算子耗时分解（DevExec，显存常驻路径）。

回答：im2col 之后剩下的 9.9ms 花在哪一层、哪一类算子。
"""
import collections
import json
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.frontend.onnx_frontend import OnnxFrontend

NAME = sys.argv[1] if len(sys.argv) > 1 else "resnet18"

graph = OnnxFrontend().load(rf"models\{NAME}.onnx")
x = np.random.RandomState(0).randn(*graph.shape_of(graph.inputs[0].name)).astype(np.float32)
ex = DevExec(graph)
ex.run({graph.inputs[0].name: x})   # 预热 + 建 workspace

per_type = collections.defaultdict(float)
per_op = []
K = 5   # 每算子连续入队 K 遍再同步：clFinish 单次固定开销约 5ms，逐算子同步会把总时间放大 3x
N = 3
for _ in range(N):
    for op in graph.ops:
        t0 = time.perf_counter()
        for _ in range(K):
            ex._call(op)
        ex.cl.finish()
        dt = (time.perf_counter() - t0) * 1e6 / K
        per_type[op.type] += dt
        per_op.append((dt, op.type, op.name, tuple(graph.shape_of(op.outputs[0]))))

total = sum(per_type.values()) / N
print(f"total {total/1000:.2f} ms")
for k, v in sorted(per_type.items(), key=lambda kv: -kv[1]):
    print(f"  {k:18s} {v/N:9.1f} us  {100*v/sum(per_type.values()):5.1f}%")

print("\nTop 12:")
for dt, t, n, s in sorted(per_op, key=lambda r: -r[0])[:12]:
    print(f"  {dt:8.1f} us  {t:6s} {str(s):22s} {n}")

with open(rf"bench\s7_cl_breakdown_{NAME}.json", "w", encoding="utf-8") as f:
    json.dump({"model": NAME, "total_us": round(total, 1),
               "per_type_us": {k: round(v / N, 1) for k, v in per_type.items()},
               "top_ops": [{"us": round(d, 1), "type": t, "name": n, "shape": list(s)}
                           for d, t, n, s in sorted(per_op, key=lambda r: -r[0])[:20]]},
              f, ensure_ascii=False, indent=2)
ex.close()
