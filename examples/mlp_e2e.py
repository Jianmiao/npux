"""端到端：IR → VCL 编译 blob → Level Zero 执行 → 与 numpy 对拍。

这是自建后端的最小完整闭环，全程不加载 openvino.dll 的 Core。
"""

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import openvino as ov
from openvino import opset13 as ops

import npuforge as nf

OUT = os.path.join(ROOT, "probe")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(20261212)
D = 512
W = (rng.standard_normal((D, D)) * 0.05).astype(np.float16)

# ---- 1. 造 IR（OpenVINO 只当序列化工具） ----
x_param = ops.parameter([1, 64, D], np.float16, name="x")
y = ops.relu(ops.matmul(x_param, ops.constant(W), False, False), name="y")
model = ov.Model([y], [x_param], "mlp_relu")

xml_path = os.path.join(OUT, "mlp.xml")
ov.save_model(model, xml_path, compress_to_fp16=False)
xml = open(xml_path, "rb").read()
wbin = open(os.path.join(OUT, "mlp.bin"), "rb").read()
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
