"""G2 长尾算子覆盖测试：CPU IR 执行器的数值正确性（直接构图 NPUX IR）。"""
import numpy as np

from npux.backends.cpu import CpuCompiled
from npux.ir import GraphBuilder


def _run(graph, feeds):
    return CpuCompiled(graph, graph.shapes).run(feeds)


def _close(a, b, atol=1e-5):
    assert a.shape == b.shape, (a.shape, b.shape)
    assert np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))) < atol


def test_activation_and_norm_longtail_ops():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 4, 4, 4)).astype(np.float32)
    gb = GraphBuilder("act")
    gb.add_input("x", (1, 4, 4, 4), "float32")
    gb.add_weight("is", np.ones(4, np.float32))
    gb.add_weight("ib", np.zeros(4, np.float32))
    gb.add_weight("sc", np.array([1, 1, 2, 2], np.float32))
    outs = ["hs", "hg", "lr", "sp", "ss", "rd", "rc", "inorm", "lrn", "rz", "rl"]
    for nm in outs:
        gb.set_shape(nm, (1, 4, 8, 8) if nm in ("rz", "rl") else (1, 4, 4, 4), "float32")
    gb.add_op("HardSwish", ["x"], ["hs"], name="hs")
    gb.add_op("HardSigmoid", ["x"], ["hg"], name="hg", alpha=0.2, beta=0.5)
    gb.add_op("LeakyRelu", ["x"], ["lr"], name="lr", alpha=0.1)
    gb.add_op("Softplus", ["x"], ["sp"], name="sp")
    gb.add_op("Softsign", ["x"], ["ss"], name="ss")
    gb.add_op("Round", ["x"], ["rd"], name="rd")
    gb.add_op("Reciprocal", ["x"], ["rc"], name="rc")
    gb.add_op("InstanceNormalization", ["x", "is", "ib"], ["inorm"], name="inorm", epsilon=1e-5)
    gb.add_op("LRN", ["x"], ["lrn"], name="lrn", size=3, alpha=1e-3, beta=0.75, bias=1.0)
    gb.add_op("Resize", ["x", "sc"], ["rz"], name="rz", mode="nearest")
    gb.add_op("Resize", ["x", "sc"], ["rl"], name="rl", mode="linear",
              coordinate_transformation_mode="half_pixel")
    for nm in outs:
        gb.add_output(nm, (1, 4, 8, 8) if nm in ("rz", "rl") else (1, 4, 4, 4), "float32")
    r = _run(gb.build(), {"x": x})

    _close(r["hs"], x * np.clip(x + 3, 0, 6) / 6)
    _close(r["hg"], np.clip(0.2 * x + 0.5, 0, 1))
    _close(r["lr"], np.where(x >= 0, x, 0.1 * x))
    _close(r["sp"], np.logaddexp(0, x))
    _close(r["ss"], x / (1 + np.abs(x)))
    _close(r["rd"], np.round(x))
    _close(r["rc"], 1 / x)
    mu = x.mean(axis=(2, 3), keepdims=True)
    var = ((x - mu) ** 2).mean(axis=(2, 3), keepdims=True)
    _close(r["inorm"], (x - mu) / np.sqrt(var + 1e-5))
    sq = x * x
    exp = np.empty_like(x)
    for c in range(4):
        lo, hi = max(0, c - 1), min(4, c + 2)
        denom = (1.0 + (1e-3 / 3) * sq[:, lo:hi].sum(axis=1, keepdims=True)) ** 0.75
        exp[:, c:c + 1] = x[:, c:c + 1] / denom
    _close(r["lrn"], exp, atol=1e-4)
    assert r["rz"].shape == (1, 4, 8, 8) and r["rl"].shape == (1, 4, 8, 8)
    assert np.all(np.isfinite(r["rl"]))

    # 常数输入 nearest 2x 精确等于 repeat
    c = np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)
    gb2 = GraphBuilder("rz")
    gb2.add_input("c", (1, 1, 2, 2), "float32")
    gb2.add_weight("sc", np.array([1, 1, 2, 2], np.float32))
    gb2.set_shape("y", (1, 1, 4, 4), "float32")
    gb2.add_op("Resize", ["c", "sc"], ["y"], name="rz", mode="nearest")
    gb2.add_output("y", (1, 1, 4, 4), "float32")
    y = _run(gb2.build(), {"c": c})["y"]
    _close(y, np.repeat(np.repeat(c, 2, axis=2), 2, axis=3))


def test_reduce_index_longtail_ops():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 3, 4)).astype(np.float32)
    gb = GraphBuilder("red")
    gb.add_input("x", (1, 3, 4), "float32")
    gb.add_input("shp", (2,), "int64")
    gb.add_weight("k", np.array(0, np.int64))
    gb.add_weight("kk", np.array(2, np.int64))
    gb.set_shape("rmin", (1, 1, 4), "float32")
    gb.add_op("ReduceMin", ["x"], ["rmin"], name="rmin", axes=[1], keepdims=1)
    gb.set_shape("rprod", (1, 3), "float32")
    gb.add_op("ReduceProd", ["x"], ["rprod"], name="rprod", axes=[2], keepdims=0)
    gb.set_shape("lsm", (1, 3, 4), "float32")
    gb.add_op("LogSoftmax", ["x"], ["lsm"], name="lsm", axis=2)
    gb.set_shape("cos", (2, 3), "float32")
    gb.add_op("ConstantOfShape", ["shp"], ["cos"], name="cos",
              value=np.array([0.5], np.float32))
    gb.set_shape("tri", (1, 3, 4), "float32")
    gb.add_op("Trilu", ["x", "k"], ["tri"], name="tri", upper=1)
    gb.set_shape("am", (1, 3), "int64")
    gb.add_op("ArgMax", ["x"], ["am"], name="am", axis=2, keepdims=0)
    gb.set_shape("an", (1, 3), "int64")
    gb.add_op("ArgMin", ["x"], ["an"], name="an", axis=2, keepdims=0)
    gb.set_shape("tv", (1, 3, 2), "float32")
    gb.set_shape("ti", (1, 3, 2), "int64")
    gb.add_op("TopK", ["x", "kk"], ["tv", "ti"], name="tk", axis=2, largest=1)
    outs = [("rmin", "float32"), ("rprod", "float32"), ("lsm", "float32"),
            ("cos", "float32"), ("tri", "float32"), ("am", "int64"),
            ("an", "int64"), ("tv", "float32"), ("ti", "int64")]
    for nm, dt in outs:
        gb.add_output(nm, gb.shapes[nm], dt)
    r = _run(gb.build(), {"x": x, "shp": np.array([2, 3], np.int64)})
    _close(r["rmin"], x.min(axis=1, keepdims=True))
    _close(r["rprod"], x.prod(axis=2))
    mval = x.max(axis=2, keepdims=True)
    _close(r["lsm"], x - mval - np.log(np.exp(x - mval).sum(axis=2, keepdims=True)))
    _close(r["cos"], np.full((2, 3), 0.5, np.float32))
    tri = np.triu(x)
    _close(r["tri"], tri)
    assert r["am"].tolist() == x.argmax(axis=2).tolist()
    assert r["an"].tolist() == x.argmin(axis=2).tolist()
    order = np.argsort(-x, axis=2)[..., :2]
    _close(r["tv"], np.take_along_axis(x, order, axis=2))
    assert r["ti"].tolist() == order.tolist()