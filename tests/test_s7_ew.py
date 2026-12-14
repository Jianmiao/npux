"""S7-16 回归：Clip 的 float 标量传递、LayerNormalization。

Clip 这一条是踩过的坑：CL.launch 曾把所有 Python 标量按 c_int32 传，
`hi=6.0` 被当成整数 6 写进 4 字节，内核按 float 读出来是 8.4e-45，
于是 min(max(x,0), 8.4e-45) 把整个输出压成 0（mobilenetv2 的 cos 掉到 0.20）。
"""
import numpy as np

from npuforge.backends.gpu.cl_dev import DevExec
from npuforge.ir import GraphBuilder

rng = np.random.RandomState(0)


def _cos(a, b):
    return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_clip_float_bounds():
    x = (rng.randn(4, 8, 5, 5) * 3).astype(np.float32)
    gb = GraphBuilder("clip")
    gb.add_input("x", x.shape, dtype="float32")
    gb.add_weight("lo", np.array(0.0, np.float32))
    gb.add_weight("hi", np.array(6.0, np.float32))
    gb.add_op("Clip", ["x", "lo", "hi"], ["y"])
    gb.add_output("y", x.shape, dtype="float32")
    gb.set_shape("y", x.shape, "float32")
    y = DevExec(gb.build()).run({"x": x})["y"]

    ref = np.clip(x, 0.0, 6.0)
    assert np.isfinite(y).all()
    assert abs(float(y.max()) - float(ref.max())) < 1e-5
    assert _cos(y, ref) > 0.999999


def test_layernorm_matches_numpy():
    rows, D = 17, 384
    x = (rng.randn(rows, D).astype(np.float32) * 2 + 0.5)
    g = rng.randn(D).astype(np.float32)
    b = rng.randn(D).astype(np.float32)
    gb = GraphBuilder("ln")
    gb.add_input("x", (rows, D), dtype="float32")
    gb.add_weight("g", g)
    gb.add_weight("b", b)
    gb.add_op("LayerNormalization", ["x", "g", "b"], ["y"], epsilon=1e-5)
    gb.add_output("y", (rows, D), dtype="float32")
    gb.set_shape("y", (rows, D), "float32")
    y = DevExec(gb.build()).run({"x": x})["y"]

    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    ref = (x - mu) / np.sqrt(var + 1e-5) * g + b
    assert _cos(y, ref) > 0.999999
    assert float(np.abs(y - ref).max()) < 1e-4
