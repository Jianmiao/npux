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


def _exec_single_op(rt, op, feeds, attrs=None):
    from npux.ir import GraphBuilder

    gb = GraphBuilder(f"z23_{op}")
    names = []
    for name, arr in feeds.items():
        arr = np.asarray(arr)
        gb.add_input(name, arr.shape, "float32")
        names.append(name)
    out_shape = tuple(next(iter(feeds.values())).shape)
    gb.set_shape("y", out_shape, "float32")
    gb.add_op(op, names, ["y"], **(attrs or {}))
    gb.add_output("y", out_shape, "float32")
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