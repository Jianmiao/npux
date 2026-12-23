"""Z23 语义矩阵：已有 IR 算子的参数边界必须走通用零编译分解。

当前批次先覆盖参数化激活（LeakyRelu/Elu/Selu/HardSigmoid）的任意参数与非规则
形状，断言 compile_calls=0 且与 NumPy 参考数值对齐。后续批次继续扩充算子维度。
"""

from __future__ import annotations

import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(KDIR, "manifest.json")),
    reason="未发现 artifacts/zero_kernels/manifest.json",
)


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _exec_single_op(rt, op, feeds, attrs=None, out_shape=None, out_dtype="float32"):
    from npux.ir import GraphBuilder

    gb = GraphBuilder(f"z23_{op}")
    names = []
    for name, arr in feeds.items():
        arr = np.asarray(arr)
        if arr.dtype == np.int64:
            dtype = "int64"
        elif arr.dtype == np.int32:
            dtype = "int32"
        elif arr.dtype == np.bool_:
            dtype = "bool"
        else:
            dtype = "float32"
        gb.add_input(name, arr.shape, dtype)
        names.append(name)
    if out_shape is None:
        out_shape = tuple(next(iter(feeds.values())).shape)
    out_shape = tuple(out_shape)
    gb.set_shape("y", out_shape, out_dtype)
    gb.add_op(op, names, ["y"], **(attrs or {}))
    gb.add_output("y", out_shape, out_dtype)
    return rt.execute(gb.build(), feeds)["y"]


@pytest.fixture(scope="module")
def rt():
    from npux.zero_runtime import ZeroCompileRuntime

    runtime = ZeroCompileRuntime(kernel_dir=KDIR)
    yield runtime
    runtime.close()


_SHAPES = [(7,), (2, 3, 70), (1, 5, 13, 17)]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize(
    "op,attrs,ref_fn",
    [
        ("LeakyRelu", {"alpha": 0.2},
         lambda x: np.where(x > 0, x, 0.2 * x)),
        ("Elu", {"alpha": 0.5},
         lambda x: np.where(x > 0, x, 0.5 * np.expm1(x))),
        ("Selu", {"alpha": 1.2, "gamma": 1.3},
         lambda x: 1.3 * np.where(x > 0, x, 1.2 * np.expm1(x))),
        ("HardSigmoid", {"alpha": 0.2, "beta": 0.3},
         lambda x: np.clip(x * 0.2 + 0.3, 0.0, 1.0)),
    ],
)
def test_param_activations_zero_compile_matrix(rt, shape, op, attrs, ref_fn):
    rng = np.random.default_rng(2300 + sum(shape))
    x = _f32(rng.standard_normal(shape) * 1.5)
    y = _exec_single_op(rt, op, {"x": x}, attrs=attrs)
    ref = _f32(ref_fn(x))
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))
    assert float(np.abs(y - ref).max()) < 5e-3
    st = rt.stats()
    assert st["compile_calls"] == 0


@pytest.mark.parametrize(
    "starts,ends,axes,steps,ref_slice",
    [
        ([-1], [-100], [1], [-2], (slice(None), slice(None, None, -2), slice(None))),
        ([2 ** 31 - 1], [-2 ** 31], [2], [-1], (slice(None), slice(None), slice(None, None, -1))),
        ([1], [6], [1], [2], (slice(None), slice(1, 6, 2), slice(None))),
    ],
)
def test_slice_arbitrary_step(rt, starts, ends, axes, steps, ref_slice):
    rng = np.random.default_rng(2311)
    x = _f32(rng.standard_normal((3, 8, 9)))
    ref = x[ref_slice]
    from npux.ir import GraphBuilder

    gb = GraphBuilder("z23_slice_step")
    gb.add_input("x", x.shape, "float32")
    gb.set_shape("y", ref.shape, "float32")
    gb.add_op("Slice", ["x"], ["y"], starts=starts, ends=ends, axes=axes, steps=steps)
    gb.add_output("y", ref.shape, "float32")
    y = rt.execute(gb.build(), {"x": x})["y"]
    assert y.shape == ref.shape
    assert float(np.abs(y - ref).max()) < 1e-6
    assert rt.stats()["compile_calls"] == 0


@pytest.mark.parametrize("mode", ["constant", "reflect", "replicate", "wrap", "symmetric"])
def test_pad_modes(rt, mode):
    rng = np.random.default_rng(2322)
    x = _f32(rng.standard_normal((1, 2, 5, 6)))
    pads = [0, 0, 1, 1, 0, 0, 2, 2]
    from npux.ir import GraphBuilder

    gb = GraphBuilder(f"z23_pad_{mode}")
    gb.add_input("x", x.shape, "float32")
    out_shape = (1, 2, 8, 10)
    gb.set_shape("y", out_shape, "float32")
    gb.add_op("Pad", ["x"], ["y"], pads=pads, mode=mode, value=0.25)
    gb.add_output("y", out_shape, "float32")
    y = rt.execute(gb.build(), {"x": x})["y"]
    np_mode = {"replicate": "edge"}.get(mode, mode)
    kw = {"constant_values": 0.25} if mode == "constant" else {}
    ref = np.pad(x, ((0, 0), (0, 0), (1, 2), (1, 2)), mode=np_mode, **kw).astype(np.float32)
    assert y.shape == ref.shape
    assert float(np.abs(y - ref).max()) < 1e-6
    assert rt.stats()["compile_calls"] == 0


def test_gemm_alpha_beta(rt):
    rng = np.random.default_rng(2333)
    x = _f32(rng.standard_normal((2, 3)))
    w = _f32(rng.standard_normal((3, 4)))
    c = _f32(rng.standard_normal((4,)))
    from npux.ir import GraphBuilder

    gb = GraphBuilder("z23_gemm_alpha_beta")
    for name, arr in (("x", x), ("w", w), ("c", c)):
        gb.add_input(name, arr.shape, "float32")
    gb.set_shape("y", (2, 4), "float32")
    gb.add_op("Gemm", ["x", "w", "c"], ["y"], alpha=0.5, beta=2.0)
    gb.add_output("y", (2, 4), "float32")
    y = rt.execute(gb.build(), {"x": x, "w": w, "c": c})["y"]
    ref = _f32(0.5 * (x @ w) + 2.0 * c)
    assert float(np.abs(y - ref).max()) < 2e-3
    assert rt.stats()["compile_calls"] == 0


def _same_pads(in_h, in_w, k, stride, upper):
    out_h = (in_h + stride - 1) // stride
    out_w = (in_w + stride - 1) // stride
    pad_h = max((out_h - 1) * stride + k - in_h, 0)
    pad_w = max((out_w - 1) * stride + k - in_w, 0)
    if upper:
        pt, pb = pad_h // 2, pad_h - pad_h // 2
        pl, pr = pad_w // 2, pad_w - pad_w // 2
    else:
        pb, pt = pad_h // 2, pad_h - pad_h // 2
        pr, pl = pad_w // 2, pad_w - pad_w // 2
    return (pt, pl, pb, pr), (out_h, out_w)


def _pool_ref(x, mode, k, stride, pads, count_include_pad):
    pt, pl, pb, pr = pads
    fill = -np.inf if mode == "MaxPool" else 0.0
    xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)),
                mode="constant", constant_values=fill)
    n, c, h, w = x.shape
    hp, wp = xp.shape[2:]
    oh = (hp - k) // stride + 1
    ow = (wp - k) // stride + 1
    out = np.empty((n, c, oh, ow), np.float32)
    for i in range(oh):
        for j in range(ow):
            win = xp[:, :, i * stride:i * stride + k, j * stride:j * stride + k]
            if mode == "MaxPool":
                out[:, :, i, j] = win.max(axis=(2, 3))
            else:
                total = win.sum(axis=(2, 3))
                if count_include_pad:
                    denom = k * k
                else:
                    h0, w0 = i * stride, j * stride
                    ih0, ih1 = max(h0, pt), min(h0 + k, pt + h)
                    iw0, iw1 = max(w0, pl), min(w0 + k, pl + w)
                    denom = max(ih1 - ih0, 0) * max(iw1 - iw0, 0)
                out[:, :, i, j] = total / denom
    return out


@pytest.mark.parametrize("mode", ["MaxPool", "AveragePool"])
@pytest.mark.parametrize("auto_pad", ["SAME_UPPER", "SAME_LOWER"])
@pytest.mark.parametrize("count_include_pad", [0, 1])
def test_pool_auto_pad_same(rt, mode, auto_pad, count_include_pad):
    rng = np.random.default_rng(2341)
    x = _f32(rng.standard_normal((1, 3, 7, 9)))
    pads, (oh, ow) = _same_pads(7, 9, 3, 2, auto_pad == "SAME_UPPER")
    attrs = dict(kernel_shape=[3, 3], strides=[2, 2], auto_pad=auto_pad)
    if mode == "AveragePool":
        attrs["count_include_pad"] = count_include_pad
    y = _exec_single_op(rt, mode, {"x": x}, attrs=attrs, out_shape=(1, 3, oh, ow))
    ref = _pool_ref(x, mode, 3, 2, pads, count_include_pad)
    assert y.shape == ref.shape
    assert float(np.abs(y - ref).max()) < 5e-3
    assert rt.stats()["compile_calls"] == 0


@pytest.mark.parametrize("mode", ["MaxPool", "AveragePool"])
def test_pool_ceil_mode(rt, mode):
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(2342)
    x = _f32(rng.standard_normal((1, 2, 5, 7)))
    xt = torch.from_numpy(x)
    if mode == "MaxPool":
        ref = F.max_pool2d(xt, 2, stride=2, ceil_mode=True).numpy()
    else:
        ref = F.avg_pool2d(xt, 2, stride=2, ceil_mode=True,
                           count_include_pad=False).numpy()
    y = _exec_single_op(rt, mode, {"x": x},
                        attrs={"kernel_shape": [2, 2], "strides": [2, 2],
                               "ceil_mode": 1},
                        out_shape=ref.shape)
    assert y.shape == ref.shape
    assert float(np.abs(y - ref).max()) < 5e-3
    assert rt.stats()["compile_calls"] == 0


@pytest.mark.parametrize("auto_pad", ["SAME_UPPER", "SAME_LOWER"])
def test_conv_auto_pad_same(rt, auto_pad):
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(2343)
    x = _f32(rng.standard_normal((1, 3, 7, 9)))
    w = _f32(rng.standard_normal((4, 3, 3, 3)) * 0.2)
    b = _f32(rng.standard_normal((4,)) * 0.1)
    pads, (oh, ow) = _same_pads(7, 9, 3, 2, auto_pad == "SAME_UPPER")
    pt, pl, pb, pr = pads
    xt = F.pad(torch.from_numpy(x), (pl, pr, pt, pb))
    ref = F.conv2d(xt, torch.from_numpy(w), torch.from_numpy(b), stride=2).numpy()
    y = _exec_single_op(rt, "Conv", {"x": x, "w": w, "b": b},
                        attrs={"auto_pad": auto_pad, "strides": [2, 2],
                               "dilations": [1, 1], "group": 1},
                        out_shape=(1, 4, oh, ow))
    assert y.shape == ref.shape
    assert _cos(y, ref) > 0.999
    assert float(np.abs(y - ref).max()) < 1.5e-2
    assert rt.stats()["compile_calls"] == 0


def _cos(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


@pytest.mark.parametrize("reduction", ["none", "add", "mul", "max", "min"])
def test_scatter_nd_reduction(rt, reduction):
    x = _f32(np.arange(12).reshape(4, 3))
    idx = np.array([[1], [3], [1], [-1]], np.int64)
    upd = _f32([[1, 1, 1], [2, 2, 2], [10, 10, 10], [100, 100, 100]])
    ref = x.copy()
    for i, u in zip(idx.reshape(-1), upd):
        c = int(i) if i >= 0 else int(i) + x.shape[0]
        if reduction == "none":
            ref[c] = u
        elif reduction == "add":
            ref[c] = ref[c] + u
        elif reduction == "mul":
            ref[c] = ref[c] * u
        elif reduction == "max":
            ref[c] = np.maximum(ref[c], u)
        else:
            ref[c] = np.minimum(ref[c], u)
    y = _exec_single_op(rt, "ScatterND", {"x": x, "idx": idx, "upd": upd},
                        attrs={"reduction": reduction}, out_shape=x.shape)
    assert float(np.abs(y - ref).max()) < 5e-3
    assert rt.stats()["compile_calls"] == 0


def test_reduce_empty_and_noop(rt):
    from npux.zero_runtime import UnsupportedOpError

    x0 = np.empty((2, 0, 3), np.float32)
    y_sum = _exec_single_op(rt, "ReduceSum", {"x": x0},
                            attrs={"axes": [1], "keepdims": 1},
                            out_shape=(2, 1, 3))
    assert y_sum.shape == (2, 1, 3) and np.all(y_sum == 0)
    y_prod = _exec_single_op(rt, "ReduceProd", {"x": x0},
                             attrs={"axes": [1], "keepdims": 1},
                             out_shape=(2, 1, 3))
    assert np.all(y_prod == 1)
    y_mean = _exec_single_op(rt, "ReduceMean", {"x": x0},
                             attrs={"axes": [1], "keepdims": 1},
                             out_shape=(2, 1, 3))
    assert np.isnan(y_mean).all()
    with pytest.raises(UnsupportedOpError):
        _exec_single_op(rt, "ReduceMax", {"x": x0},
                        attrs={"axes": [1], "keepdims": 1},
                        out_shape=(2, 1, 3))
    x1 = _f32(np.arange(6).reshape(2, 3))
    y_noop = _exec_single_op(rt, "ReduceSum", {"x": x1},
                             attrs={"axes": [], "keepdims": 0,
                                    "noop_with_empty_axes": 1},
                             out_shape=x1.shape)
    assert np.array_equal(y_noop, x1)
    x2 = np.empty((0, 3), np.float32)
    y_empty = _exec_single_op(rt, "ReduceSum", {"x": x2},
                              attrs={"axes": [1], "keepdims": 0},
                              out_shape=(0,))
    assert y_empty.shape == (0,)
    assert rt.stats()["compile_calls"] == 0


def test_layernorm_optional_affine(rt):
    rng = np.random.default_rng(2351)
    x = _f32(rng.standard_normal((2, 5, 7)))
    eps = 0.25
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    base = (x - mean) / np.sqrt(var + eps)
    y0 = _exec_single_op(rt, "LayerNormalization", {"x": x},
                         attrs={"axis": -1, "epsilon": eps}, out_shape=x.shape)
    assert float(np.abs(y0 - base).max()) < 5e-3
    scale = _f32(rng.standard_normal((7,)))
    y1 = _exec_single_op(rt, "LayerNormalization",
                         {"x": x, "scale": scale},
                         attrs={"axis": -1, "epsilon": eps}, out_shape=x.shape)
    assert float(np.abs(y1 - base * scale).max()) < 5e-3
    assert rt.stats()["compile_calls"] == 0


def test_cast_gather_and_topk(rt):
    x = _f32([-2.7, -0.2, 0.2, 3.9])
    y_i32 = _exec_single_op(rt, "Cast", {"x": x}, attrs={"to": 6},
                            out_shape=x.shape, out_dtype="int32")
    assert np.array_equal(y_i32, x.astype(np.int32))
    y_bool = _exec_single_op(rt, "Cast", {"x": x}, attrs={"to": 9},
                             out_shape=x.shape, out_dtype="bool")
    assert np.array_equal(y_bool, x != 0)
    data = _f32(np.arange(12).reshape(3, 4))
    idx = np.array([-1, 0, -2], np.int64)
    y_g = _exec_single_op(rt, "Gather", {"data": data, "idx": idx},
                          attrs={"axis": 0}, out_shape=(3, 4))
    assert np.array_equal(y_g, data[[-1, 0, -2]])
    arg = _f32([[1, 5, 5, 2], [3, 3, 1, 3]])
    y_arg = _exec_single_op(rt, "ArgMax", {"x": arg},
                            attrs={"axis": -1, "keepdims": 0},
                            out_shape=(2,), out_dtype="int64")
    assert np.array_equal(np.asarray(y_arg), np.array([1, 0], np.int64))
    top = _f32([[4, 1, 3, 1, 2], [7, 0, 9, 2, 8]])
    y_top = _exec_single_op(rt, "TopK", {"x": top},
                            attrs={"k": 2, "axis": -1, "largest": 0,
                                   "sorted": 0}, out_shape=(2, 2))
    ref_top = np.sort(top, axis=-1)[:, :2]
    assert np.array_equal(y_top, ref_top)
    assert rt.stats()["compile_calls"] == 0