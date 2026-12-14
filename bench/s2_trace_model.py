"""任意模型按采样点截子图对拍，定位误差累积发生在哪一段。用法：脚本 <onnx> [采样点数]"""
import os
import sys

import numpy as np
import onnx
import onnx.utils
import openvino as ov

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

src = sys.argv[1]
n_sample = int(sys.argv[2]) if len(sys.argv) > 2 else 8
DT = sys.argv[3] if len(sys.argv) > 3 else "float16"
tag = os.path.splitext(os.path.basename(src))[0]
TMP = os.path.join(ROOT, "bench", "ir", "trace", tag)
os.makedirs(TMP, exist_ok=True)

m = onnx.load(src)
nodes = list(m.graph.node)
in_name = m.graph.input[0].name
in_shape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]

rng = np.random.default_rng(11)
x = rng.standard_normal(in_shape).astype(np.float32)

idxs = sorted({max(0, int(round(i * (len(nodes) - 1) / (n_sample - 1)))) for i in range(n_sample)})
core = ov.Core()


def cos(a, b):
    a, b = a.ravel().astype(np.float32), b.ravel().astype(np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


print(f"{tag}: nodes={len(nodes)} 采样点={idxs}")
prev = None
for i in idxs:
    n = nodes[i]
    out = n.output[0]
    sub = os.path.join(TMP, f"p{i}.onnx")
    try:
        onnx.utils.extract_model(src, sub, [in_name], [out])
        cm = core.compile_model(sub, "CPU")
        y_true = np.asarray(cm([x])[cm.output(0)])
        g = OnnxFrontend().load(sub)
        xml, wbin = export_ir(g, weight_dtype=DT)
        xp = os.path.join(TMP, f"p{i}.xml")
        open(xp, "wb").write(xml)
        open(os.path.join(TMP, f"p{i}.bin"), "wb").write(wbin)
        cm2 = core.compile_model(core.read_model(xp), "CPU")
        y_ir = np.asarray(cm2([x])[cm2.output(0)])
        c = cos(y_true, y_ir)
        mx = float(np.abs(y_true - y_ir).max())
        delta = "" if prev is None else f"  Δcos={prev - c:+.2e}"
        print(f"  {i:>4} {n.op_type:<18} {str(y_true.shape):<18} cos={c:.8f} max_abs={mx:.2e}{delta}")
        prev = c
    except Exception as e:
        print(f"  {i:>4} {n.op_type:<18} FAIL {type(e).__name__}: {str(e)[:90]}")
