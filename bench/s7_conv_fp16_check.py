"""fp16 conv 在各卷积配置下的数值（与 numpy 对拍）。"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)

# (Cin, H, k, stride, pad, Cout)
CASES = [
    (3, 224, 7, 2, 3, 64),      # conv1：ksz=147，S7-14 补零到 148
    (64, 56, 3, 1, 1, 64),      # stage2
    (64, 56, 3, 2, 1, 128),     # 下采样 3x3 s2
    (64, 56, 1, 2, 0, 128),     # 下采样 1x1 s2
    (256, 14, 1, 2, 0, 512),
    (512, 7, 3, 1, 1, 512),     # 最坏情况
    (128, 28, 3, 1, 1, 128),
]


def run_case(Cin, H, k, stride, pad, Cout, fp16):
    DevExec.FP16_CONV = fp16
    x = rng.randn(1, Cin, H, H).astype(np.float32)
    w = (rng.randn(Cout, Cin, k, k) * 0.05).astype(np.float32)
    b = rng.randn(Cout).astype(np.float32)
    OH = (H + 2 * pad - k) // stride + 1
    gb = GraphBuilder("c")
    gb.add_input("x", x.shape, dtype="float32")
    gb.add_weight("w", w)
    gb.add_weight("b", b)
    gb.add_op("Conv", ["x", "w", "b"], ["y"], pads=[pad] * 4, strides=[stride, stride])
    gb.add_output("y", (1, Cout, OH, OH), dtype="float32")
    gb.set_shape("y", (1, Cout, OH, OH), "float32")
    ex = DevExec(gb.build())
    y = ex.run({"x": x})["y"]

    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ref = np.zeros_like(y)
    for i in range(OH):
        for j in range(OH):
            patch = xp[:, :, i * stride:i * stride + k, j * stride:j * stride + k]
            ref[:, :, i, j] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3]))
    ref += b.reshape(1, -1, 1, 1)
    cos = float(np.dot(y.ravel(), ref.ravel()) / (np.linalg.norm(y) * np.linalg.norm(ref)))
    return cos, float(np.abs(y - ref).max())


for (Cin, H, k, s, p, Cout) in CASES:
    c32, d32 = run_case(Cin, H, k, s, p, Cout, False)
    c16, d16 = run_case(Cin, H, k, s, p, Cout, True)
    flag = "" if c16 > 0.999 else "  <-- BAD"
    print(f"Cin={Cin:3d} H={H:3d} k={k} s={s} p={p} Cout={Cout:3d} | "
          f"fp32 cos={c32:.8f} | fp16 cos={c16:.8f} max_abs={d16:.2e}{flag}")
