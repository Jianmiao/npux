"""生成 solver 需要的各类算子的参考 IR，用于确认 IR v11 里的层类型与属性名。"""

import os
import re

import numpy as np
import openvino as ov
from openvino import opset13 as ops

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench", "ir")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(5)

D = 8
x = ops.parameter([1, 4, D], np.float16, name="x")
scale = ops.constant(np.ones(D, np.float16))
bias = ops.constant(np.zeros(D, np.float16))
w = ops.constant((rng.standard_normal((D, D)) * 0.1).astype(np.float16))

ln = ops.layer_norm(x, scale, bias, epsilon=1e-5, axis=-1, name="ln")
y = ops.softmax(ln, axis=-1, name="sm")
t = ops.transpose(y, [0, 2, 1], name="tp")
r = ops.reshape(t, [1, D, 4], special_zero=False, name="rs")
sl = ops.slice(r, [0, 0, 0], [1, D, 2], [1, 2, 3], name="sl")
g = ops.gather(sl, ops.constant(np.array([0, 1], np.int64)), 1, name="gt")
cc = ops.concat([g, g], 1, name="cc")
e = ops.erf(cc, name="erf")
sq = ops.sqrt(ops.abs(e, name="abs0"), name="sq")
mm = ops.matmul(sq, w, False, False, name="mm")
out = ops.add(mm, ops.constant(np.ones((1, 4, D), np.float16)), name="out")

m = ov.Model([out], [x], "ops_ref")
p = os.path.join(OUT, "ov_ref_ops.xml")
ov.save_model(m, p, compress_to_fp16=False)
print("saved", p)

txt = open(p).read()
# 只打印关键层（跳过 sample/const 的大段 dim）
for block in re.split(r"(?=\t\t<layer )", txt):
    if "<layer " in block and not re.search(r'type="(Const|Parameter|Result)"', block):
        head = block.split("\n")[0].strip()
        data = re.search(r"<data[^>]*/>", block)
        print(head)
        if data:
            print("    ", data.group(0))
print("\n--- 全部层类型 ---")
print(re.findall(r'type="([A-Za-z0-9_]+)"', txt))
