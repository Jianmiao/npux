"""端到端：自研 IR → VCL 编译 blob → Level Zero 执行 → 与 numpy 对拍。

这是自建后端的最小完整闭环，只借 VCL 编译器 C API，不加载 OpenVINO runtime。
"""

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from npux.ir import GraphBuilder
from npux.frontend.ir_export import export_ir
import npux as nf

OUT = os.path.join(ROOT, "probe")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(20261212)
D = 512
W = (rng.standard_normal((D, D)) * 0.05).astype(np.float16)

# ---- 1. 造自研 IR 并导出 VCL 可编译的 XML/BIN ----
gb = GraphBuilder("mlp_relu")
gb.add_input("x", (1, 64, D), "float16")
gb.add_weight("W", W)
gb.add_op("MatMul", ["x", "W"], ["mm"], name="mm")
gb.set_shape("mm", (1, 64, D), "float16")
gb.add_op("Relu", ["mm"], ["y"], name="y")
gb.set_shape("y", (1, 64, D), "float16")
gb.add_output("y", (1, 64, D), "float16")
xml, wbin = export_ir(gb.build(), weight_dtype="float16")
xml_path = os.path.join(OUT, "mlp.xml")
with open(xml_path, "wb") as f:
    f.write(xml)
print(f"[1] IR  xml={len(xml)}B  weights={len(wbin)}B")

# ---- 2. 编译 ----
with nf.Compiler() as c:
    print(f"[2] compiler id={c.info.id}")
    print(f"    version={c.info.version} opsets={c.info.supported_opsets} vcl_api={c.info.vcl_api}")
    t = time.perf_counter()
    blob = c.compile(
        xml, wbin,
        inputs=[nf.TensorSpec(0, "f16", 3)],
        outputs=[nf.TensorSpec(0, "f16", 3)],
    )
    compile_ms = (time.perf_counter() - t) * 1000
print(f"    blob={len(blob)}B  magic={blob[:4]}  {compile_ms:.0f} ms")
blob_path = os.path.join(OUT, "mlp.blob")
open(blob_path, "wb").write(blob)
print(f"    saved -> {blob_path}")

# ---- 3. 运行时 ----
rt = nf.Runtime()
print(f"[3] NPU driver ok, graph exts={len(rt.extensions)}")
g = rt.load(blob)
print(f"    load {g.load_ms:.1f} ms  initStage={g.init_stage}")
for a in g.args:
    kind = "in " if a.is_input else "out"
    print(f"    {kind} [{a.index}] {a.name!r} {a.shape} {a.precision} layout={a.layout}")

# ---- 4. 推理 ----
xin = rng.standard_normal((1, 64, D)).astype(np.float16)
t = time.perf_counter()
out = g.run({"x": xin})
run_ms = (time.perf_counter() - t) * 1000
y_npu = out["y"]
print(f"[4] run {run_ms:.2f} ms  out {y_npu.shape}")

# ---- 5. 对拍 ----
ref = np.maximum(xin.astype(np.float32) @ W.astype(np.float32), 0.0)
err = np.abs(y_npu.astype(np.float32) - ref)
rel = err / (np.abs(ref) + 1e-3)
print(f"[5] max abs err={err.max():.4f}  mean={err.mean():.5f}  max rel={rel.max():.4f}")
print(f"    cosine={float((y_npu.astype(np.float32).ravel() @ ref.ravel()) / (np.linalg.norm(y_npu.astype(np.float32)) * np.linalg.norm(ref) + 1e-9)):.6f}")

# ---- 6. 稳定态延迟 ----
for _ in range(3):
    g.run({"x": xin})
t = time.perf_counter()
N = 20
for _ in range(N):
    g.run({"x": xin})
print(f"[6] steady avg {(time.perf_counter()-t)/N*1000:.2f} ms/infer  (batch1, 1x64x512 matmul 512x512)")

g.close()
