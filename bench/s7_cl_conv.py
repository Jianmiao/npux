"""S7-2 验证 2：ClExecutor 的 Conv 路径（含 depthwise + bias）与 numpy 对拍。"""
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.backends.gpu.cl_ops import ClExecutor
from npuforge.ir import GraphBuilder


def ref_conv(x, w, bias, stride, pad):
    n, cin, h, wd = x.shape
    cout, cg, kh, _ = w.shape
    grp = cin // cg
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (kh, kh), axis=(2, 3))[:, :, ::stride, ::stride]
    out = np.empty((n, cout, win.shape[2], win.shape[3]), np.float32)
    og = cout // grp
    for g in range(grp):
        out[:, g * og:(g + 1) * og] = np.einsum(
            "ncijkl,ockl->noij", win[:, g * cg:(g + 1) * cg], w[g * og:(g + 1) * og])
    return out + (0 if bias is None else bias.reshape(1, -1, 1, 1))


rng = np.random.default_rng(22)
bad = 0
for tag, xs, ws, stride, pad, use_bias in (
        ("3x224->8 k7s2 p3", (1, 3, 32, 32), (8, 3, 7, 7), 2, 3, True),
        ("dw 8x12 k3s1", (1, 8, 12, 12), (8, 1, 3, 3), 1, 1, False)):
    x = (rng.standard_normal(xs) * 0.2).astype(np.float32)
    w = (rng.standard_normal(ws) * 0.1).astype(np.float32)
    bias = (rng.standard_normal(ws[0]) * 0.1).astype(np.float32) if use_bias else None

    b = GraphBuilder("conv_chain")
    b.add_input("x", xs, "float32")
    b.add_weight("w", w)
    ins = ["x", "w"]
    if bias is not None:
        b.add_weight("b", bias)
        ins.append("b")
    b.add_op("Conv", ins, ["y"], strides=[stride, stride], pads=[pad] * 4,
             dilations=[1, 1], group=xs[1] // ws[1])
    oh = (xs[2] + 2 * pad - ws[2]) // stride + 1
    ow = (xs[3] + 2 * pad - ws[3]) // stride + 1
    b.set_shape("y", (xs[0], ws[0], oh, ow), "float32")
    b.add_output("y", (xs[0], ws[0], oh, ow), "float32")
    g = b.build()

    ex = ClExecutor(g)
    out = ex.run({"x": x})["y"]
    ref = ref_conv(x, w, bias, stride, pad)
    err = float(np.abs(out - ref).max())
    print(f"{tag}: shape={out.shape} max_abs={err:.3e} {'PASS' if err < 1e-5 else 'FAIL'}")
    bad += err >= 1e-5
    ex.close()
sys.exit(1 if bad else 0)
