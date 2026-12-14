"""让 OpenVINO 生成 depthwise 的参考 IR，对照 group 应该怎么写。"""

import os

import numpy as np
import openvino as ov
from openvino import opset13 as ops

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench", "ir")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(3)

x = ops.parameter([1, 32, 16, 16], np.float16, name="x")
W = ops.constant((rng.standard_normal((32, 1, 3, 3)) * 0.1).astype(np.float16))

import inspect

print("group_convolution:", inspect.signature(ops.group_convolution))
print("convolution:", inspect.signature(ops.convolution))

W5 = ops.constant((rng.standard_normal((32, 1, 1, 3, 3)) * 0.1).astype(np.float16))
y = ops.group_convolution(x, W5, [1, 1], [1, 1], [1, 1], [1, 1], "explicit", "dw")
print("built with group_convolution, filters shape", W5.get_shape())

m = ov.Model([y], [x], "dw_ref")
p = os.path.join(OUT, "ov_ref_depthwise.xml")
ov.save_model(m, p, compress_to_fp16=False)
print("saved", p)
print(open(p).read())
