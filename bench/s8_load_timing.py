"""S8-3：测 blob 装载成本，量化「自己当 loader」到底能省多少。

三段分开测：
  A. 驱动装载（Graph 构造，UMD 解析 ELF + 分配 + 重定位 + 建图）
  B. 我们自己的 loader（Blob.load + layout + apply_relocations，纯 Python）
  C. 稳态执行（warm 后 20 次平均）
"""
import sys
import time

sys.path.insert(0, ".")
import numpy as np

from npuforge.blob import Blob
from npuforge.zero import Graph, Runtime

PATH = sys.argv[1] if len(sys.argv) > 1 else "probe/mlp.blob"

# ---- B: 自己的 loader ----
t0 = time.perf_counter()
b = Blob.load(PATH)
t1 = time.perf_counter()
b.layout()
t2 = time.perf_counter()
ext = {s.name: s.addr for s in b.undef_symbols()}
r = b.apply_relocations(ext)
t3 = time.perf_counter()
own_ms = 1000 * (t3 - t0)
print(f"[自研 loader] 解析 {1000*(t1-t0):6.2f} ms  "
      f"地址规划 {1000*(t2-t1):6.3f} ms  重定位 {1000*(t3-t2):6.2f} ms  "
      f"({r['applied']} 条)")
print(b.describe())

# ---- A + C: 驱动 ----
rt = Runtime()
blob = open(PATH, "rb").read()
t0 = time.perf_counter()
g = Graph(rt, blob)
t1 = time.perf_counter()
print(f"[驱动装载]   Graph(init=True) {1000*(t1-t0):7.2f} ms  "
      f"({len(blob)/1e6:.2f} MB)")

ins = g.inputs
print("输入:", [(a.name, a.shape, a.dtype) for a in ins])
print("输出:", [(a.name, a.shape, a.dtype) for a in g.outputs])
feeds = {a.name: np.random.rand(*a.shape).astype(a.dtype) for a in ins}

out = g.run(feeds)
for _ in range(3):
    g.run(feeds)
ts = []
for _ in range(20):
    s = time.perf_counter()
    g.run(feeds)
    ts.append(time.perf_counter() - s)
ts = np.array(ts) * 1e3
load_ms = 1000 * (t1 - t0)
print(f"[稳态执行]   {np.median(ts):.3f} ms  (min {ts.min():.3f} / max {ts.max():.3f})")
print("输出样例:", {k: (v.shape, float(np.abs(v).mean())) for k, v in out.items()})
print(f"\n[对比] 驱动装载 {load_ms:.1f} ms vs 自研 loader {own_ms:.1f} ms "
      f"({len(blob)/1e6:.2f} MB, 驱动有效 {(len(blob)/1e6)/(load_ms/1e3):.2f} GB/s)")
