"""逐层切子图对拍：ONNX 原图 vs 我们导出的 IR，定位第一处数值不符的算子。"""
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

SRC = os.path.join(ROOT, "models", "resnet18.onnx")
TMP = os.path.join(ROOT, "bench", "ir", "trace")
os.makedirs(TMP, exist_ok=True)

m = onnx.load(SRC)
nodes = list(m.graph.node)
rng = np.random.default_rng(7)
x = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)

core = ov.Core()
rows = []
for i, n in enumerate(nodes):
    out = n.output[0]
    sub = os.path.join(TMP, f"sub_{i}.onnx")
    try:
        onnx.utils.extract_model(SRC, sub, ["input"], [out])
    except Exception as e:
        rows.append((i, n.op_type, None, None, f"extract_fail {e}"))
        continue
    try:
        cm = core.compile_model(sub, "CPU")
        y_true = np.asarray(cm([x])[cm.output(0)]).astype(np.float32).ravel()
    except Exception as e:
        rows.append((i, n.op_type, None, None, f"onnx_fail {str(e)[:60]}"))
        continue
    try:
        g = OnnxFrontend().load(sub)
        xml, wbin = export_ir(g)
        xp = os.path.join(TMP, f"sub_{i}.xml")
        open(xp, "wb").write(xml)
        open(os.path.join(TMP, f"sub_{i}.bin"), "wb").write(wbin)
        cm2 = core.compile_model(core.read_model(xp), "CPU")
        y_ir = np.asarray(cm2([x])[cm2.output(0)]).astype(np.float32).ravel()
    except Exception as e:
        rows.append((i, n.op_type, None, None, f"ir_fail {str(e)[:60]}"))
        continue
    cos = float(y_true @ y_ir / (np.linalg.norm(y_true) * np.linalg.norm(y_ir) + 1e-12))
    mx = float(np.abs(y_true - y_ir).max())
    rows.append((i, n.op_type, cos, mx, ""))

bad = [r for r in rows if r[2] is not None and r[2] < 0.99999]
for r in rows[:6]:
    print(f"  {r[0]:>2} {r[1]:<18} cos={r[2] if r[2] is None else round(r[2], 8)} max_abs={r[3]} {r[4]}")
print("...")
for r in rows[-4:]:
    print(f"  {r[0]:>2} {r[1]:<18} cos={r[2] if r[2] is None else round(r[2], 8)} max_abs={r[3]} {r[4]}")
print(f"\n总节点={len(rows)}  首处不符={bad[0][:4] if bad else '无'}  不达标数={len(bad)}")
