"""列出 5 个模型用到的全部算子类型，作为 IR 导出器的补齐清单。"""

import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from npuforge.frontend.onnx_frontend import OnnxFrontend

MODELS = os.path.join(ROOT, "models")
FILES = ["resnet18.onnx", "mobilenetv2.onnx", "bert-base.onnx",
         "whisper-tiny-encoder.onnx", "qwen2.5-0.5b-prefill.onnx"]

allc = Counter()
per = {}
for f in FILES:
    p = os.path.join(MODELS, f)
    if not os.path.exists(p):
        print(f"{f}: missing")
        continue
    g = OnnxFrontend().load(p)
    c = Counter(op.type for op in g.ops)
    per[f] = dict(c)
    allc.update(c)
    print(f"{f:28s} nodes={len(g.ops):5d} types={len(c):2d}  {dict(c)}")

print("\n=== 全模型算子并集 ===")
for t, n in allc.most_common():
    print(f"  {t:24s} {n}")
print(f"\n共 {len(allc)} 种")

json.dump({"per_model": per, "union": dict(allc)},
          open(os.path.join(ROOT, "bench", "s2_op_inventory.json"), "w"),
          indent=2, ensure_ascii=False)
