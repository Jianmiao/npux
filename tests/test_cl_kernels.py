"""S7 自研 OpenCL kernel 的正确性回归。

只验数值，不比性能（性能在 bench/s7_opencl.py，需要真实形状与竞品基线）。
四个 kernel：gemm / gemv 分支 / conv2d / conv2d_dw / softmax。
"""
import numpy as np
import pytest

from npuforge.cl import CL
from npuforge.cl import kernels as K


@pytest.fixture(scope="module")
def cl():
    try:
        rt = CL()
    except Exception as e:  # 没有可用 GPU 时跳过，不算失败
        pytest.skip(f"没有可用 OpenCL GPU: {e}")
    yield rt
    rt.release()


def ref_conv(x, w, stride, pad):
    n, cin, h, wd = x.shape
    cout, cg, kh, kw = w.shape
    grp = cin // cg
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))
    win = win[:, :, ::stride, ::stride]
    oh, ow = win.shape[2], win.shape[3]
    out = np.empty((n, cout, oh, ow), np.float32)
    og = cout // grp
    for g in range(grp):
        out[:, g * og:(g + 1) * og] = np.einsum(
            "ncijkl,ockl->noij", win[:, g * cg:(g + 1) * cg],
            w[g * og:(g + 1) * og], optimize=True)
    return out


def test_gemm_float4_block(cl):
    rng = np.random.default_rng(3)
    A = (rng.standard_normal((64, 32)) * 0.1).astype(np.float32)
    B = (rng.standard_normal((32, 128)) * 0.1).astype(np.float32)
    # 不传 program：wrapper 会按 M 选 gemv(GEMM_SRC) 或 gemm_k(GEMM2_SRC)
    out = K.gemm(cl, A, B)
    ref = A @ B
    assert out.shape == ref.shape
    assert np.abs(out - ref).max() < 1e-5


def test_gemv_small_m(cl):
    """M=1 走 gemv 分支，分类头就是这个形状。"""
    rng = np.random.default_rng(4)
    A = (rng.standard_normal((1, 512)) * 0.1).astype(np.float32)
    B = (rng.standard_normal((512, 1000)) * 0.1).astype(np.float32)
    # 不传 program：wrapper 会按 M 选 gemv(GEMM_SRC) 或 gemm_k(GEMM2_SRC)
    out = K.gemm(cl, A, B)
    ref = A @ B
    assert np.abs(out - ref).max() < 1e-5


@pytest.mark.parametrize("xs,ws,stride,pad", [
    ((1, 3, 16, 16), (8, 3, 3, 3), 1, 1),
    ((1, 8, 16, 16), (16, 8, 3, 3), 2, 1),
    ((1, 16, 12, 12), (16, 16, 3, 3), 1, 1),
])
def test_conv2d(cl, xs, ws, stride, pad):
    rng = np.random.default_rng(5)
    x = (rng.standard_normal(xs) * 0.2).astype(np.float32)
    w = (rng.standard_normal(ws) * 0.1).astype(np.float32)
    prog = cl.program(K.CONV_SRC)
    out = K.conv2d(cl, x, w, None, stride, pad, prog)
    ref = ref_conv(x, w, stride, pad)
    assert out.shape == ref.shape
    assert np.abs(out - ref).max() < 1e-4


def test_conv2d_depthwise(cl):
    """depthwise 必须走专用 kernel：块内共享输入通道在 group=Cin 时是错的（踩过，5.4e-01）。"""
    rng = np.random.default_rng(6)
    x = (rng.standard_normal((1, 8, 12, 12)) * 0.2).astype(np.float32)
    w = (rng.standard_normal((8, 1, 3, 3)) * 0.1).astype(np.float32)
    prog = cl.program(K.CONV_SRC)
    out = K.conv2d(cl, x, w, None, 1, 1, prog)
    ref = ref_conv(x, w, 1, 1)
    assert np.abs(out - ref).max() < 1e-4


def test_softmax_rows(cl):
    rng = np.random.default_rng(7)
    x = rng.standard_normal((37, 150)).astype(np.float32)
    out = K.softmax(cl, x, cl.program(K.SOFTMAX_SRC))
    e = np.exp(x - x.max(-1, keepdims=True))
    ref = e / e.sum(-1, keepdims=True)
    assert np.abs(out - ref).max() < 1e-6
    assert np.allclose(out.sum(-1), 1.0, atol=1e-5)
