"""P5-2：验证「部分算子落 CPU、其余落 NPU」的混合回退。

用例 `bench/artifacts/p5/abs_relu.onnx`：Abs → Relu → Abs → Add。
`Abs` 不在 QueryNetwork 能力表里（NPU 判不支持），CPU 执行器有实现；
`Relu` / `Add` 在 NPU 能力表里。自动选端应切成 4 段交替，且数值与纯 CPU 对得上。
"""
import json
import os
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf  # noqa: E402

P = os.path.join(ROOT, "bench", "artifacts", "p5", "abs_relu.onnx")
x = np.random.RandomState(0).randn(1, 8).astype(np.float32)

m = nf.load(P, device="auto")
y = list(m.run({"x": x}).values())[0]
cg = list(m._compiled.values())[0]
plan = getattr(cg, "plan", None)
segs = [(s.backend, len(s.ops)) for s in plan.segments] if plan else []
m.close()

c = nf.load(P, device="cpu")
ref = list(c.run({"x": x}).values())[0]
c.close()

max_abs = float(np.abs(np.asarray(y) - ref).max())
mixed = len({b for b, _ in segs}) > 1
rep = {
    "model": "abs_relu.onnx",
    "segments": [{"backend": b, "ops": n} for b, n in segs],
    "mixed": mixed,
    "npu_ops": sum(n for b, n in segs if b == "npu"),
    "cpu_ops": sum(n for b, n in segs if b == "cpu"),
    "max_abs_vs_cpu": max_abs,
    "pass": bool(mixed and max_abs < 2e-3),
}
print(json.dumps(rep, ensure_ascii=False, indent=2))
json.dump(rep, open(os.path.join(ROOT, "bench", "p5_fallback.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
raise SystemExit(0 if rep["pass"] else 1)
