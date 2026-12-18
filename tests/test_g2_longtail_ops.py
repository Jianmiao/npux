"""G2 长尾算子覆盖测试：新增 CPU IR 执行器的数值正确性（经 OnnxFrontend → IR）。"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from npux.backends.cpu import CpuCompiled
from npux.frontend.onnx_frontend import OnnxFrontend


def _model(nodes, inputs, outputs, inits=(), opset=18):
    g = helper.make_graph(
        nodes, "g2",
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in inputs],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in outputs],
        [numpy_helper.from_array(np.asarray(a), n) for n, a in inits],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 9
    return m


def _run(model, feeds):
    g = OnnxFrontend().load_proto(model, "g2", fold=False)
    return CpuCompiled(g, g.shapes).run(feeds)


def _close(a, b, atol=1e-5):
    assert a.shape == b.shape, (a.shape, b.shape)
    assert np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))) < atol


def test_activation_and_norm_longtail_ops():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 4, 4, 4)).astype(np.float32)
    x0 = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4])
    nodes = [
        helper.make_node("HardSwish", ["x"], ["hs"]),
        helper.make_node("HardSigmoid", ["x"], ["hg"], alpha=0.2, beta=0.5),
        helper.make_node("LeakyRelu", ["x"], ["lr"], alpha=0.1),
        helper.make_node("Softplus", ["x"], ["sp"]),
        helper.make_node("Softsign", ["x"], ["ss"]),
        helper.make_node("Round", ["x"], ["rd"]),
        helper.make_node("Reciprocal", ["x"], ["rc"]),
        helper.make_node("InstanceNormalization", ["x", "is", "ib"], ["inorm"], epsilon=1e-5),
        helper.make_node("LRN", ["x"], ["lrn"], size=3, alpha=1e-3, beta=0.75, bias=1.0),
        helper.make_node("Resize", ["x", "", "sc"], ["rz"], mode="nearest"),
        helper.make_node("Resize", ["x", "", "sc"], ["rl"], mode="linear",
                         coordinate_transformation_mode="half_pixel"),
    ]
    outs = ["hs", "hg", "lr", "sp", "ss", "rd", "rc", "inorm", "lrn", "rz", "rl"]
    g = helper.make_graph(
        nodes, "act",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4])],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in outs],
        [numpy_helper.from_array(np.ones(4, np.float32), "is"),
         numpy_helper.from_array(np.zeros(4, np.float32), "ib"),
         numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "sc")],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    r = _run(m, {"x": x})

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
    # LRN: 通道 0..3 窗口 size=3
    sq = x * x
    exp = np.empty_like(x)
    for c in range(4):
        lo, hi = max(0, c - 1), min(4, c + 2)
        denom = (1.0 + (1e-3 / 3) * sq[:, lo:hi].sum(axis=1, keepdims=True)) ** 0.75
        exp[:, c:c + 1] = x[:, c:c + 1] / denom
    _close(r["lrn"], exp, atol=1e-4)
    # nearest half_pixel 2x: 中心采样落在原像素附近；只查形状与有限性
    assert r["rz"].shape == (1, 4, 8, 8) and r["rl"].shape == (1, 4, 8, 8)
    assert np.all(np.isfinite(r["rl"]))
    # 常数输入 nearest 2x 精确等于 repeat
    c = np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)
    g2 = helper.make_graph(
        [helper.make_node("Resize", ["c", "", "sc"], ["y"], mode="nearest")], "rz",
        [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4, 4])],
        [numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "sc")],
    )
    m2 = helper.make_model(g2, opset_imports=[helper.make_opsetid("", 18)])
    m2.ir_version = 9
    y = _run(m2, {"c": c})["y"]
    _close(y, np.repeat(np.repeat(c, 2, axis=2), 2, axis=3))


def test_reduce_index_longtail_ops():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 3, 4)).astype(np.float32)
    nodes = [
        helper.make_node("ReduceMin", ["x"], ["rmin"], axes=[1], keepdims=1),
        helper.make_node("ReduceProd", ["x"], ["rprod"], axes=[2], keepdims=0),
        helper.make_node("LogSoftmax", ["x"], ["lsm"], axis=2),
        helper.make_node("ConstantOfShape", ["shp"], ["cos"], value=numpy_helper.from_array(np.array([0.5], np.float32))),
        helper.make_node("Trilu", ["x", "k"], ["tri"], upper=1),
        helper.make_node("ArgMax", ["x"], ["am"], axis=2, keepdims=0),
        helper.make_node("ArgMin", ["x"], ["an"], axis=2, keepdims=0),
        helper.make_node("TopK", ["x", "kk"], ["tv", "ti"], axis=2, largest=1),
    ]
    outs = [("rmin", TensorProto.FLOAT), ("rprod", TensorProto.FLOAT), ("lsm", TensorProto.FLOAT),
            ("cos", TensorProto.FLOAT), ("tri", TensorProto.FLOAT), ("am", TensorProto.INT64),
            ("an", TensorProto.INT64), ("tv", TensorProto.FLOAT), ("ti", TensorProto.INT64)]
    g = helper.make_graph(
        nodes, "red",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4]),
         helper.make_tensor_value_info("shp", TensorProto.INT64, [2])],
        [helper.make_tensor_value_info(n, t, None) for n, t in outs],
        [numpy_helper.from_array(np.array(0, np.int64), "k"),
         numpy_helper.from_array(np.array(2, np.int64), "kk")],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    r = _run(m, {"x": x, "shp": np.array([2, 3], np.int64)})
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