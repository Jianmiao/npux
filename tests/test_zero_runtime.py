"""零编译运行时（npux.zero_runtime）回归测试。

验证三件事：
1. 预编译算子内核库可加载，任意权重/任意新拓扑由 host 分块组合执行，不触发编译；
2. 换权重或换未见过的拓扑不增加已加载内核图，compile_calls 恒为 0；
3. 新进程只 import npux.zero_runtime 时不会把 npux.vcl 拉进进程。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ROOT, "artifacts", "zero_kernels")

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(KDIR, "manifest.json")),
    reason="未发现 artifacts/zero_kernels/manifest.json（开发期运行 bench/build_zero_kernels.py）",
)


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _np_unary(kind, x):
    if kind == "Relu":
        return np.maximum(x, 0.0)
    if kind == "Sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if kind == "Tanh":
        return np.tanh(x)
    if kind == "Silu":
        return x / (1.0 + np.exp(-x))
    raise AssertionError(kind)


def _build_unseen_graph_a(seed=123):
    """未见过的拓扑 A：40 → 96 → 40（SiLU + 残差）→ 32 → 64（ReLU）。"""
    rng = np.random.default_rng(seed)
    x = _f32(rng.standard_normal((1, 40)))
    w = {
        "w1": _f32(rng.standard_normal((40, 96)) * 0.12), "b1": _f32(rng.standard_normal(96) * 0.05),
        "w2": _f32(rng.standard_normal((96, 40)) * 0.12), "b2": _f32(rng.standard_normal(40) * 0.05),
        "w3": _f32(rng.standard_normal((40, 32)) * 0.12), "b3": _f32(rng.standard_normal(32) * 0.05),
        "w4": _f32(rng.standard_normal((32, 64)) * 0.12), "b4": _f32(rng.standard_normal(64) * 0.05),
    }
    from npux.ir import GraphBuilder
    gb = GraphBuilder("unseen_topo_a")
    gb.add_input("x", (1, 40), "float32")
    gb.set_shape("h1", (1, 96)); gb.add_op("MatMul", ["x", "w1"], ["h1"])
    gb.set_shape("a1", (1, 96)); gb.add_op("Add", ["h1", "b1"], ["a1"])
    gb.set_shape("s1", (1, 96)); gb.add_op("Silu", ["a1"], ["s1"])
    gb.set_shape("h2", (1, 40)); gb.add_op("MatMul", ["s1", "w2"], ["h2"])
    gb.set_shape("a2", (1, 40)); gb.add_op("Add", ["h2", "b2"], ["a2"])
    gb.set_shape("r", (1, 40)); gb.add_op("Add", ["a2", "x"], ["r"])
    gb.set_shape("h3", (1, 32)); gb.add_op("MatMul", ["r", "w3"], ["h3"])
    gb.set_shape("a3", (1, 32)); gb.add_op("Add", ["h3", "b3"], ["a3"])
    gb.set_shape("h4", (1, 64)); gb.add_op("MatMul", ["a3", "w4"], ["h4"])
    gb.set_shape("a4", (1, 64)); gb.add_op("Add", ["h4", "b4"], ["a4"])
    gb.set_shape("y", (1, 64)); gb.add_op("Relu", ["a4"], ["y"])
    gb.add_output("y", (1, 64), "float32")
    g = gb.build()
    g.weights.update(w)
    return g, x, w


def _ref_a(x, w):
    h1 = x @ w["w1"] + w["b1"]
    s1 = _np_unary("Silu", h1)
    r = s1 @ w["w2"] + w["b2"] + x
    h3 = r @ w["w3"] + w["b3"]
    y = _np_unary("Relu", h3 @ w["w4"] + w["b4"])
    return y


def _build_unseen_graph_b(seed=777):
    """未见过的拓扑 B：48 → 80 → 48（Sigmoid 残差）→ 64 → LayerNorm → Softmax。"""
    rng = np.random.default_rng(seed)
    x = _f32(rng.standard_normal((1, 48)))
    w = {
        "w1": _f32(rng.standard_normal((48, 80)) * 0.10), "b1": _f32(rng.standard_normal(80) * 0.04),
        "w2": _f32(rng.standard_normal((80, 48)) * 0.10), "b2": _f32(rng.standard_normal(48) * 0.04),
        "w3": _f32(rng.standard_normal((48, 64)) * 0.10), "b3": _f32(rng.standard_normal(64) * 0.04),
        "ln_s": _f32(rng.uniform(0.8, 1.2, 64)), "ln_b": _f32(rng.standard_normal(64) * 0.02),
    }
    from npux.ir import GraphBuilder
    gb = GraphBuilder("unseen_topo_b")
    gb.add_input("x", (1, 48), "float32")
    gb.set_shape("h1", (1, 80)); gb.add_op("MatMul", ["x", "w1"], ["h1"])
    gb.set_shape("a1", (1, 80)); gb.add_op("Add", ["h1", "b1"], ["a1"])
    gb.set_shape("s1", (1, 80)); gb.add_op("Sigmoid", ["a1"], ["s1"])
    gb.set_shape("h2", (1, 48)); gb.add_op("MatMul", ["s1", "w2"], ["h2"])
    gb.set_shape("a2", (1, 48)); gb.add_op("Add", ["h2", "b2"], ["a2"])
    gb.set_shape("r", (1, 48)); gb.add_op("Mul", ["a2", "x"], ["r"])
    gb.set_shape("h3", (1, 64)); gb.add_op("MatMul", ["r", "w3"], ["h3"])
    gb.set_shape("a3", (1, 64)); gb.add_op("Add", ["h3", "b3"], ["a3"])
    gb.set_shape("ln", (1, 64)); gb.add_op("LayerNormalization", ["a3", "ln_s", "ln_b"], ["ln"],
                                            axis=-1, epsilon=1e-5)
    gb.set_shape("y", (1, 64)); gb.add_op("Softmax", ["ln"], ["y"], axis=1)
    gb.add_output("y", (1, 64), "float32")
    g = gb.build()
    g.weights.update(w)
    return g, x, w


def _ref_b(x, w):
    h1 = x @ w["w1"] + w["b1"]
    s1 = _np_unary("Sigmoid", h1)
    r = (s1 @ w["w2"] + w["b2"]) * x
    a3 = r @ w["w3"] + w["b3"]
    mu = a3.mean(-1, keepdims=True)
    var = ((a3 - mu) ** 2).mean(-1, keepdims=True)
    ln = (a3 - mu) / np.sqrt(var + 1e-5) * w["ln_s"] + w["ln_b"]
    e = np.exp(ln - ln.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def test_manifest_kernel_library_metadata():
    doc = json.load(open(os.path.join(KDIR, "manifest.json"), encoding="utf-8"))
    assert doc["format"] == 1
    assert doc["tile"] == {"vec": 64, "k": 64, "n": 64, "m": 1024,
                           "elem_vec": 65536,
                           "elem_wide_vec": 1048576,
                           "elem_4m_vec": 4194304}
    kinds = {v["kind"] for v in doc["kernels"].values()}
    assert {"linear", "linear_mtile", "linear_mtile_k256_n128", "linear_mtile_k256_n64",
            "add", "sub", "mul", "div", "relu", "silu", "gelu_tanh", "geglu_tanh", "sigmoid", "tanh",
            "exp", "softmax", "layernorm", "reduce_sum", "reduce_max", "affine", "affine_wide", "affine_relu",
            "linear_mtile_k256_n128_relu", "linear_mtile_k256_n64_relu", "add_relu",
            "linear_mtile_k512_n128", "linear_mtile_m64_k1024_n256",
            "linear_mtile_m64_k1024_n512",
            "linear_mtile_m64_k1280_n256", "linear_mtile_m64_k1280_n512",
            "linear_mtile_m64_k2048_n512",
            "linear_mtile_m64_k1024_n256_relu", "linear_mtile_m256_k1024_n256",
            "linear_mtile_m256_k2304_n512", "linear_mtile_m256_k2304_n512_relu",
            "linear_mtile_m64_k2304_n512", "linear_mtile_m64_k64_n512",
            "linear_mtile_m2048_k1152_n128", "linear_mtile_m2048_k1152_n256",
            "linear_mtile_m2048_k1152_n64",
            "linear_mtile_k2304_n256", "linear_mtile_k2304_n256_relu",
            "linear_mtile_k2304_n512", "linear_mtile_k2304_n512_relu",
            "linear_mtile_m256_k640_n640", "linear_mtile_m256_k640_n640_relu",
            "linear_mtile_m2048_k256_n64", "linear_mtile_m2048_k256_n64_relu",
            "linear_mtile_m4096_k32_n128", "linear_mtile_m4096_k32_n128_relu",
            "linear_mtile_m4096_k1152_n128", "linear_mtile_m4096_k1152_n128_relu",
            "linear_mtile_m4096_k1152_n16", "linear_mtile_m4096_k1152_n16_relu",
            "linear_mtile_k1152_n256", "linear_mtile_k1152_n256_relu",
            "linear_mtile_k1152_n128", "linear_mtile_k1152_n128_relu",
            "linear_mtile_m256_k2304_n256", "linear_mtile_m256_k2304_n256_relu",
            "linear_mtile_m256_k256_n512", "linear_mtile_m256_k256_n512_relu",
            "linear_mtile_k128_n256_relu", "linear_mtile_k128_n256",
            "linear_mtile_m64_k4608_n16", "linear_mtile_m64_k4608_n16_relu",
            "linear_mtile_m64_k512_n512", "linear_mtile_m64_k512_n512_relu",
            "reduce_sum_mrow", "reduce_max_mrow", "reduce_min_mrow", "reduce_prod_mrow",
            "reduce_sum_mrow_m4096", "reduce_max_mrow_m4096",
            "reduce_sum_mrow_m16384", "reduce_max_mrow_m16384",
            "reduce_min", "reduce_prod", "abs", "neg", "sqrt", "log", "erf",
            "reciprocal", "ceil", "floor", "round", "softsign", "hardswish",
            "hardsigmoid", "elu", "selu", "leakyrelu", "max", "min", "pow",
            "mod"} <= kinds
    assert len(doc["kernels"]) == 697
    assert {
        "flash_attn_sm_b10_m512_n8192_d64",
        "flash_attn_sm_b10_m1024_n128_d64",
        "flash_attn_sm_b20_m1024_n2048_d64",
        "flash_attn_sm_b20_m1024_n128_d64",
        "flash_attn_sml_b10_m512_n8192_d64",
        "flash_attn_sml_b20_m1024_n2048_d64",
        "flash_attn_sml_b20_m2048_n2048_d64",
        "flash_attn_sml_b10_m1024_n80_d64",
        "flash_attn_sml_b20_m1024_n80_d64",
        "flash_attn_sml_b10_m1024_n8192_d64_f16",
        "flash_attn_sml_b20_m2048_n2048_d64_f16",
        "flash_attn_sml_b10_m1024_n80_d64_f16",
        "flash_attn_sml_b20_m1024_n80_d64_f16",
        "flash_attn_sml_b10_m2048_n80_d64_f16",
        "flash_attn_sml_b20_m2048_n80_d64_f16",
        "linear_mtile_k1280_n640_f16",
        "conv2d_f16_n1_c320_h64_w64_o320_k3x3_s1x1_p1",
        "conv2d_f16_n1_c640_h64_w64_o640_k3x3_s1x1_p1",
        "conv2d_f16_n1_c1280_h64_w64_o1280_k3x3_s1x1_p1",
        "conv2d_f16_n1_c320_h64_w64_o640_k1x1_s1x1_p0",
        "conv2d_f16_n1_c320_h36_w36_o320_k3x3_s1x1_p1",
        "affine_silu_conv2d_f16_n1_c1280_h36_w36_o1280_k3x3_s1x1_p1",
        "conv2d_f16_n1_c640_h72_w72_o640_k3x3_s1x1_p1",
        "affine_silu_conv2d_f16_n1_c320_h72_w72_o320_k3x3_s1x1_p1",
    } <= kinds
    assert {
        "layernorm_gemm_m1024_k640_n640_f16",
        "layernorm_gemm_m512_k1280_n1280_f16",
        "layernorm_gemm_m2048_k1280_n1280_f16",
        "layernorm_qkv_m1024_k640_n640_f16",
        "layernorm_qkv_m512_k1280_n1280_f16",
        "layernorm_qkvcat_m2048_k1280_n1280_f16",
        "layernorm_qkvcat_m1024_k640_n640_f16",
        "layernorm_ffn2_m1024_c640_h2560_f16",
        "layernorm_ffn2_m1024_c1280_h5120_f16",
        "layernorm_ffn2_m2048_c1280_h5120_f16",
        "layernorm_ffn2_m2048_c640_h2560_f16",
        "linear_mtile_k640_n640_f16",
        "linear_mtile_m256_k640_n640_f16",
        "linear_mtile_k1024_n640_f16",
        "linear_mtile_k1024_n512_f16",
        "linear_mtile_k640_n512_f16",
        "linear_mtile_k2560_n640_f16",
    } <= kinds
    assert {"affine_silu", "affine_silu_w1m", "affine_silu_w4m",
            "affine_silu_conv2d_n1_c512_h64_w64_o512_k3x3_s1x1_p1",
            "affine_silu_conv2d_n1_c512_h64_w64_o512_k3x3_s1x1_p1_res",
            "affine_silu_conv2d_n1_c256_h256_w256_o128_k3x3_s1x1_p1",
            "sub_exp", "sub_exp_w1m", "sub_exp_w4m",
            "geglu_exact", "geglu_exact_w1m", "geglu_exact_w4m",
            "bmm_20_m256_k64_n128", "bmm_20_m512_k64_n256",
            "bmm_20_m1024_k64_n256", "bmm_10_m512_k64_n512",
            "bmm_10_m1024_k64_n512", "linear_mtile_k2048_n64",
            "linear_mtile_k4096_n64", "linear_mtile_k640_n640",
            "linear_mtile_k1024_n640", "linear_mtile_k1024_n512",
            "mul_w1m", "mul_w4m", "sub_w4m", "reduce_sum_mrow_m65536",
            "gn_sum_mrow_m16384", "gn_sum_mrow_m65536",
            "gn_stats_mrow_m16384", "gn_stats_mrow_m65536",
            "layernorm_gemm_m1024_k640_n640",
            "layernorm_gemm_m512_k1280_n1280",
            "layernorm_qkv_m1024_k640_n640",
            "layernorm_qkv_m512_k1280_n1280",
            "layernorm_ffn_m1024_c640_h2560",
            "layernorm_ffn_m512_c640_h2560",
            "layernorm_ffn_m256_c1280_h5120",
            "layernorm_ffn2_m512_c640_h2560",
            "layernorm_ffn2_m1024_c640_h2560",
            "layernorm_ffn2_m256_c1280_h5120",
            "layernorm_ffn2_m512_c1280_h5120",
            "layernorm_ffn2_m1024_c1280_h5120",
            "layernorm_ffn2_m2048_c1280_h5120",
            "flash_attn_b10_m512_n1024_d64",
            "flash_attn_b20_m512_n1024_d64",
            "quick_gelu_w1m", "geglu_tanh_w4m"} <= kinds
    assert {
        "conv2d_n1_c4_h32_w32_o4_k1x1_s1x1_p0",
        "conv2d_n1_c128_h256_w256_o128_k3x3_s1x1_p1",
        "conv2d_n1_c128_h256_w256_o128_k3x3_s1x1_p1_res",
        "conv2d_n1_c128_h257_w257_o128_k3x3_s2x2_p0",
        "conv2d_n1_c512_h128_w128_o256_k1x1_s1x1_p0_res",
        "conv2d_n1_c512_h96_w96_o512_k3x3_s1x1_p1_res",
        "conv2d_n1_c128_h1024_w1024_o3_k3x3_s1x1_p1",
        "gn_silu_conv2d_n1_c512_h96_w96_o512_g32_e1em06_k3x3_s1x1_p1",
        "gn_silu_conv2d_n1_c128_h1024_w1024_o3_g32_e1em06_k3x3_s1x1_p1",
        "softmax_scale_w9216",
        "softmax_scale_w16384",
    } <= kinds
    assert {"groupnorm_silu_n1_c512_h8_w8_g32_e1em06",
            "groupnorm_silu_n1_c512_h16_w16_g32_e1em06",
            "groupnorm_silu_n1_c256_h32_w32_g32_e1em06",
            "groupnorm_silu_n1_c128_h64_w64_g32_e1em06",
            "groupnorm_silu_n1_c1280_h8_w8_g32_e1em06",
            "groupnorm_silu_n1_c320_h16_w16_g32_e1em06",
            "groupnorm_silu_n1_c320_h8_w8_g32_e1em06",
            "groupnorm_silu_n1_c640_h16_w16_g32_e1em06",
            "groupnorm_silu_n1_c960_h16_w16_g32_e1em06",
            "groupnorm_silu_n1_c128_h32_w32_g32_e1em06",
            "groupnorm_silu_n1_c256_h16_w16_g32_e1em06",
            "groupnorm_silu_n1_c512_h64_w64_g32_e1em06",
            "groupnorm_silu_n1_c512_h128_w128_g32_e1em06",
            "groupnorm_silu_n1_c256_h128_w128_g32_e1em06",
            "groupnorm_silu_n1_c256_h256_w256_g32_e1em06",
            "groupnorm_silu_n1_c128_h128_w128_g32_e1em06",
            "groupnorm_silu_n1_c128_h256_w256_g32_e1em06"} <= kinds
    assert {"groupnorm_n1_c512_h8_w8_g32_e1em06", "groupnorm_n1_c512_h16_w16_g32_e1em06",
            "groupnorm_n1_c512_h32_w32_g32_e1em06", "groupnorm_n1_c256_h32_w32_g32_e1em06",
            "groupnorm_n1_c256_h64_w64_g32_e1em06", "groupnorm_n1_c128_h64_w64_g32_e1em06",
            "groupnorm_n1_c1280_h8_w8_g32_e1em06", "groupnorm_n1_c320_h16_w16_g32_e1em06",
            "groupnorm_n1_c320_h8_w8_g32_e1em06", "groupnorm_n1_c640_h16_w16_g32_e1em06",
            "groupnorm_n1_c960_h16_w16_g32_e1em06",
            "groupnorm_n1_c128_h32_w32_g32_e1em06",
            "groupnorm_n1_c256_h16_w16_g32_e1em06",
            "groupnorm_n1_c512_h64_w64_g32_e1em06",
            "groupnorm_n1_c512_h128_w128_g32_e1em06",
            "groupnorm_n1_c256_h128_w128_g32_e1em06",
            "groupnorm_n1_c256_h256_w256_g32_e1em06",
            "groupnorm_n1_c128_h128_w128_g32_e1em06",
            "groupnorm_n1_c128_h256_w256_g32_e1em06"} <= kinds
    assert {"bmm_20_k64_n64", "bmm_20_k64_n128", "bmm_20_k128_n64",
            "bmm_10_k64_n256", "bmm_10_k256_n64", "bmm_10_k64_n128", "bmm_10_k128_n64"} <= kinds
    assert {"softmax_w256", "softmax_w77", "softmax_scale_w64",
            "softmax_scale_w1024", "softmax_scale_w4096"} <= kinds
    assert {"softmax_scale_w256", "softmax_scale_w77"} <= kinds
    assert {"softmax_scale_w256_r2560", "softmax_scale_w77_r2560"} <= kinds
    assert {
        "gn_silu_conv2d_n1_c128_h256_w256_o128_g32_e1em06_k3x3_s1x1_p1",
        "gn_silu_conv2d_n1_c128_h256_w256_o128_g32_e1em06_k3x3_s1x1_p1_res",
        "gn_silu_conv2d_n1_c128_h256_w256_o3_g32_e1em06_k3x3_s1x1_p1",
        "gn_silu_conv2d_n1_c512_h32_w32_o512_g32_e1em06_k3x3_s1x1_p1_res",
        "gn_silu_conv2d_n1_c512_h32_w32_o8_g32_e1em06_k3x3_s1x1_p1",
        "gn_silu_conv2d_n1_c256_h512_w512_o128_g32_e1em06_k3x3_s1x1_p1",
        "gn_silu_conv2d_n1_c128_h512_w512_o128_g32_e1em06_k3x3_s1x1_p1_res",
        "gn_silu_conv2d_n1_c128_h512_w512_o3_g32_e1em06_k3x3_s1x1_p1",
    } <= kinds
    assert "layernorm_w640_r256" in kinds
    assert {"linear_mtile_m256_k960_n320", "linear_mtile_m256_k256_n320"} <= kinds
    assert {"linear_mtile_m128_k768_n768", "linear_mtile_m128_k768_n3072",
            "linear_mtile_m128_k3072_n768",
            "bmm_12x96_k64_n80", "bmm_12x96_k80_n64",
            "quick_gelu", "softmax_scale_mask_w77"} <= kinds
    assert {"linear_mtile_m128_k1280_n1280", "linear_mtile_m128_k1280_n3840",
            "linear_mtile_m128_k1280_n5120", "linear_mtile_m128_k5120_n1280",
            "linear_mtile_m80_k1280_n1280", "linear_mtile_m80_k5120_n1280",
            "bmm_20x96_k64_n80", "bmm_20x96_k80_n64",
            "softmax_scale_mask_w77_r2560"} <= kinds
    assert {f"layernorm_w{w}" for w in (32, 64, 128, 256, 512, 640, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096)} <= kinds
    for key, rec in doc["kernels"].items():
        assert rec["file"].endswith(".blob")
        assert len(rec["sha256"]) == 64


def test_unseen_topologies_zero_compile_and_weight_swap():
    from npux.ir import GraphBuilder
    from npux.zero_runtime import UnsupportedOpError, ZeroCompileRuntime

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        ga, xa, wa = _build_unseen_graph_a()
        ya = rt.execute(ga, {"x": xa})["y"]
        ra = _ref_a(xa, wa)
        assert ya.shape == (1, 64)
        assert _cos(ya, ra) > 0.9999
        assert float(np.abs(ya - ra).max()) < 5e-3
        s1 = rt.stats()
        assert s1["compile_calls"] == 0
        assert s1["graphs_loaded"] == len(s1["per_kind"])
        assert s1["graphs_loaded"] >= 4  # linear/add/silu/relu 按需加载
        calls_after_a = s1["kernel_calls"]
        assert calls_after_a > 0

        # 同拓扑换任意权重：不加载新内核图、不编译，输出跟随新权重变化
        ga2, xa2, wa2 = _build_unseen_graph_a(seed=456)
        ya2 = rt.execute(ga2, {"x": xa2})["y"]
        ra2 = _ref_a(xa2, wa2)
        assert _cos(ya2, ra2) > 0.9999
        assert float(np.abs(ya - ra2).max()) > 1e-3
        assert rt.stats()["graphs_loaded"] == s1["graphs_loaded"]
        assert rt.stats()["compile_calls"] == 0

        # 全新拓扑 B（不同宽度/激活/残差/LN/Softmax）：首次运行也不编译
        gb, xb, wb = _build_unseen_graph_b()
        yb = rt.execute(gb, {"x": xb})["y"]
        rb = _ref_b(xb, wb)
        assert yb.shape == (1, 64)
        assert abs(float(yb.sum()) - 1.0) < 2e-3
        assert _cos(yb, rb) > 0.9999
        assert float(np.abs(yb - rb).max()) < 5e-3
        s2 = rt.stats()
        assert s2["compile_calls"] == 0
        assert s2["graphs_loaded"] == len(s2["per_kind"])
        assert s2["graphs_loaded"] > s1["graphs_loaded"]  # 新增 sigmoid/mul/layernorm/softmax 等
        assert s2["kernel_calls"] > calls_after_a

        # 未覆盖算子（Softplus）明确失败，不偷偷编译/回退
        bad = GraphBuilder("unsupported")
        bad.add_input("x", (1, 64), "float32")
        bad.set_shape("y", (1, 64), "float32")
        bad.add_op("Softplus", ["x"], ["y"])
        bad.add_output("y", (1, 64), "float32")
        with pytest.raises(UnsupportedOpError):
            rt.execute(bad.build(), {"x": np.zeros((1, 64), np.float32)})
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def _ref_softmax(x, axis):
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / e.sum(axis=axis, keepdims=True)).astype(np.float32)


def _ref_layernorm(x, scale, bias, axis, eps):
    x64 = np.asarray(x, dtype=np.float64)
    shape = x64.shape
    width = int(np.prod(shape[axis:]))
    rows = x64.reshape(-1, width)
    mu = rows.mean(axis=1, keepdims=True)
    var = ((rows - mu) ** 2).mean(axis=1, keepdims=True)
    sc = np.asarray(scale, np.float64).reshape(1, width)
    bi = np.asarray(bias, np.float64).reshape(1, width)
    out = (rows - mu) / np.sqrt(var + eps) * sc + bi
    return out.reshape(shape).astype(np.float32)


def test_arbitrary_width_norm_softmax_zero_compile():
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(2026)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # 1) Softmax：任意宽度（非 64 倍数 / 整除 / 全负数 / 非末轴）
        sm_cases = [
            ((2, 3, 100), 2, "generic_partial_tile"),
            ((2, 3, 100), 1, "generic_non_last_axis"),
            ((4, 130), -1, "generic_130"),
            ((7,), 0, "generic_1d"),
            ((2, 5, 64), -1, "fused_vec64"),
            ((2, 64, 3), 1, "fused_vec64_middle_axis"),
            ((2, 3, 33), -1, "generic_33"),
            ((2, 5, 256), -1, "fused_w256"),
            ((2, 5, 77), -1, "fused_w77_pad80"),
        ]
        for shape, axis, tag in sm_cases:
            # 全负数分布，验证 padding 不污染 ReduceMax（否则概率会偏小/错位）
            x = _f32(rng.standard_normal(shape) * 3.0 - 20.0)
            gb = GraphBuilder(f"sm_{tag}")
            gb.add_input("x", shape, "float32")
            gb.set_shape("y", shape, "float32")
            gb.add_op("Softmax", ["x"], ["y"], axis=axis)
            gb.add_output("y", shape, "float32")
            y = rt.execute(gb.build(), {"x": x})["y"]
            ref = _ref_softmax(x, axis)
            assert y.shape == shape
            assert _cos(y, ref) > 0.9999, tag
            assert float(np.abs(y - ref).max()) < 5e-3, tag
            assert float(np.abs(y.sum(axis=axis) - 1.0).max()) < 5e-3, tag
            assert rt.stats()["compile_calls"] == 0

        # 2) LayerNorm：任意宽度 / 任意 epsilon / 多尾维归一化 / 非零 bias
        ln_cases = [
            ((2, 3, 130), 2, 1e-5, (130,), (130,), "generic_130"),
            ((2, 3, 129), 2, 1e-5, (129,), (129,), "generic_partial_tile"),
            ((2, 48), 1, 1e-5, (48,), (48,), "generic_48"),
            ((5,), 0, 1e-5, (5,), (5,), "generic_1d"),
            ((3, 64), 1, 1e-5, (64,), (64,), "fused_vec64"),
            ((3, 64), 1, 1e-3, (64,), (64,), "generic_vec64_eps1e-3"),
            ((2, 4, 8), 1, 1e-5, (4, 8), (4, 8), "generic_multi_dim_norm"),
        ]
        for shape, axis, eps, wshape, bshape, tag in ln_cases:
            x = _f32(rng.standard_normal(shape) * 2.0)
            width = int(np.prod(shape[axis:]))
            w = _f32(rng.uniform(0.5, 1.5, size=width)).reshape(wshape)
            b = _f32(rng.standard_normal(width) * 0.1).reshape(bshape)
            gb = GraphBuilder(f"ln_{tag}")
            gb.add_input("x", shape, "float32")
            gb.add_input("w", wshape, "float32")
            gb.add_input("b", bshape, "float32")
            gb.set_shape("y", shape, "float32")
            gb.add_op("LayerNormalization", ["x", "w", "b"], ["y"],
                      axis=axis, epsilon=eps)
            gb.add_output("y", shape, "float32")
            y = rt.execute(gb.build(), {"x": x, "w": w, "b": b})["y"]
            ref = _ref_layernorm(x, w, b, axis, eps)
            assert y.shape == shape
            assert _cos(y, ref) > 0.9999, tag
            assert float(np.abs(y - ref).max()) < 8e-3, tag
            assert rt.stats()["compile_calls"] == 0

        # Z9-1：任意宽度 Softmax 走 host f32 快速路径，不再产生 NPU softmax 分解
        # 的 reduce_max/sub_exp/exp 命令；既有固定宽度融合内核仍保持命中。
        per_kind = rt.stats()["per_kind"]
        assert per_kind.get("softmax_w256", 0) == 1, per_kind
        assert per_kind.get("softmax_w77", 0) == 1, per_kind
        for kind in ("div", "mul"):
            assert per_kind.get(kind, 0) > 0, kind
        assert (per_kind.get("add", 0) + per_kind.get("reduce_sum", 0)
                + sum(v for k, v in per_kind.items()
                      if k.startswith("reduce_sum_mrow"))) > 0
        loaded = rt.stats()["graphs_loaded"]
        # 再次执行任意宽度图：加载内核图数量不再增长，compile_calls 恒 0
        gb = GraphBuilder("sm_repeat")
        gb.add_input("x", (2, 3, 100), "float32")
        gb.set_shape("y", (2, 3, 100), "float32")
        gb.add_op("Softmax", ["x"], ["y"], axis=-1)
        gb.add_output("y", (2, 3, 100), "float32")
        rt.execute(gb.build(), {"x": _f32(rng.standard_normal((2, 3, 100)))})
        st = rt.stats()
        assert st["graphs_loaded"] == loaded
        assert st["compile_calls"] == 0
    finally:
        rt.close()


def _exec_single_op(rt, op, feeds, attrs=None, weights=None, out_shape=None):
    from npux.ir import GraphBuilder

    gb = GraphBuilder(f"z2_{op}")
    names = []
    for name, arr in feeds.items():
        arr = np.asarray(arr)
        gb.add_input(name, arr.shape, "float32")
        names.append(name)
    for name, arr in (weights or {}).items():
        gb.add_weight(name, np.asarray(arr))
        names.append(name)
    if out_shape is None:
        out_shape = next(iter(feeds.values())).shape
    out_shape = tuple(out_shape)
    gb.set_shape("y", out_shape, "float32")
    gb.add_op(op, names, ["y"], **(attrs or {}))
    gb.add_output("y", out_shape, "float32")
    g = gb.build()
    g.weights.update(weights or {})
    return rt.execute(g, feeds)["y"]


def test_basic_elementwise_reductions_shape_ops_zero_compile():
    import math
    from npux.ir import GraphBuilder
    from npux.zero_runtime import UnsupportedOpError, ZeroCompileRuntime

    rng = np.random.default_rng(31415)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # 1) 基础逐元素一元：任意元素数（3×70 = 210，非 64 倍数）分块
        grid = np.array([-2.3, -1.7, -1.2, -0.7, -0.3, 0.3, 0.7, 1.2, 1.7, 2.3],
                        np.float32)
        x = np.resize(grid, (3, 70)).astype(np.float32)
        pos = (np.abs(x) + 0.25).astype(np.float32)
        unary = {
            "Abs": (x, np.abs(x), False),
            "Neg": (x, -x, False),
            "Sqrt": (pos, np.sqrt(pos), False),
            "Log": (pos, np.log(pos), False),
            "Erf": (x, np.vectorize(math.erf)(x).astype(np.float32), False),
            "Reciprocal": (pos, 1.0 / pos, False),
            "Ceil": (x, np.ceil(x), True),
            "Floor": (x, np.floor(x), True),
            "Round": (x, np.round(x), True),
            "Softsign": (x, x / (1.0 + np.abs(x)), False),
            "HardSwish": (x, x * np.clip(x + 3.0, 0.0, 6.0) / 6.0, False),
            "HardSigmoid": (x, np.clip(x / 6.0 + 0.5, 0.0, 1.0), False),
            "Elu": (x, np.where(x > 0, x, np.expm1(x)), False),
            "Selu": (x, 1.0507009873554805 * np.where(
                x > 0, x, 1.6732632423543772 * np.expm1(x)), False),
            "LeakyRelu": (x, np.where(x > 0, x, 0.01 * x), False),
        }
        for op, (inp, ref, exact) in unary.items():
            y = _exec_single_op(rt, op, {"x": inp})
            assert y.shape == inp.shape, op
            if exact:
                assert np.array_equal(y, ref.astype(np.float32)), op
            else:
                assert float(np.abs(y - ref).max()) < 8e-3, op

        # 2) 基础逐元素二元 + Clip（广播形态）
        a = _f32(rng.standard_normal((2, 3, 70)) * 1.5)
        b = _f32(rng.standard_normal((1, 70)) * 1.5)
        for op, ref in (("Max", np.maximum(a, b)), ("Min", np.minimum(a, b))):
            y = _exec_single_op(rt, op, {"a": a, "b": b})
            assert y.shape == a.shape and float(np.abs(y - ref).max()) < 5e-3, op
        pa = _f32(rng.uniform(0.2, 2.0, (2, 3, 70)))
        pb = _f32(rng.uniform(-1.0, 1.5, (1, 70)))
        y = _exec_single_op(rt, "Pow", {"a": pa, "b": pb})
        assert float(np.abs(y - np.power(pa, pb)).max()) < 2e-2
        y = _exec_single_op(rt, "Clip", {"x": a}, attrs={"min": -0.5, "max": 0.7})
        assert float(np.abs(y - np.clip(a, -0.5, 0.7)).max()) < 5e-3

        # 3) 任意轴 ReduceSum/Mean/Max/Min/Prod/L2（宽度 70 非 64 倍数）
        r = _f32(rng.uniform(0.85, 1.15, (2, 3, 70)))
        reducers = {
            "ReduceSum": lambda arr, axes, keep: np.sum(arr, axis=axes, keepdims=keep),
            "ReduceMean": lambda arr, axes, keep: np.mean(arr, axis=axes, keepdims=keep),
            "ReduceMax": lambda arr, axes, keep: np.max(arr, axis=axes, keepdims=keep),
            "ReduceMin": lambda arr, axes, keep: np.min(arr, axis=axes, keepdims=keep),
            "ReduceProd": lambda arr, axes, keep: np.prod(arr, axis=axes, keepdims=keep),
        }
        r64 = r.astype(np.float64)
        for op, fn in reducers.items():
            for axes in (None, [1], [0, 2], [-1]):
                for keep in (0, 1):
                    attrs = {"keepdims": keep}
                    if axes is not None:
                        attrs["axes"] = axes
                    ref = np.asarray(fn(r64, tuple(axes) if axes is not None else None,
                                        bool(keep))).astype(np.float32)
                    y = _exec_single_op(rt, op, {"x": r}, attrs=attrs,
                                        out_shape=ref.shape)
                    assert y.shape == ref.shape, (op, axes, keep)
                    denom = max(float(np.abs(ref).max()), 1e-6)
                    assert float(np.abs(y - ref).max()) / denom < 2e-2, (op, axes, keep)
        # ReduceL2 = sqrt(sum(x^2))，覆盖非 64 宽 + 多轴
        for axes in ([1], [0, 2]):
            ref = np.sqrt(np.sum(r64 * r64, axis=tuple(axes), keepdims=False)).astype(np.float32)
            y = _exec_single_op(rt, "ReduceL2", {"x": r},
                                attrs={"axes": axes, "keepdims": 0}, out_shape=ref.shape)
            assert y.shape == ref.shape
            assert _cos(y, ref) > 0.9999

        # 4) 形状/布局/索引/类型转换（数据搬运走 host，数学仍走 NPU 内核）
        x24 = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        assert np.array_equal(
            _exec_single_op(rt, "Reshape", {"x": x24},
                            weights={"s": np.array([4, 6], np.float32)}, out_shape=(4, 6)),
            x24.reshape(4, 6))
        assert np.array_equal(
            _exec_single_op(rt, "Reshape", {"x": x24},
                            attrs={"shape": [0, -1]}, out_shape=(2, 12)),
            x24.reshape(2, 12))
        assert np.array_equal(
            _exec_single_op(rt, "Transpose", {"x": x24},
                            attrs={"perm": [2, 0, 1]}, out_shape=(4, 2, 3)),
            np.transpose(x24, (2, 0, 1)))
        xs = np.arange(6, dtype=np.float32).reshape(1, 2, 1, 3)
        assert np.array_equal(
            _exec_single_op(rt, "Squeeze", {"x": xs},
                            attrs={"axes": [0, 2]}, out_shape=(2, 3)),
            np.squeeze(xs, (0, 2)))
        assert np.array_equal(
            _exec_single_op(rt, "Squeeze", {"x": xs}, out_shape=(2, 3)),
            np.squeeze(xs))
        y = _exec_single_op(rt, "Unsqueeze", {"x": np.ones((2, 3), np.float32)},
                            attrs={"axes": [0, 3]}, out_shape=(1, 2, 3, 1))
        assert y.shape == (1, 2, 3, 1)
        assert np.array_equal(
            _exec_single_op(rt, "Flatten", {"x": x24},
                            attrs={"axis": 1}, out_shape=(2, 12)),
            x24.reshape(2, 12))
        a23 = np.ones((2, 3), np.float32)
        b25 = np.full((2, 5), 2.0, np.float32)
        assert np.array_equal(
            _exec_single_op(rt, "Concat", {"a": a23, "b": b25},
                            attrs={"axis": 1}, out_shape=(2, 8)),
            np.concatenate([a23, b25], axis=1))
        s2103 = np.arange(2 * 10 * 3, dtype=np.float32).reshape(2, 10, 3)
        assert np.array_equal(
            _exec_single_op(rt, "Slice", {"x": s2103},
                            attrs={"starts": [1, 2], "ends": [9, 8],
                                   "axes": [1, 2], "steps": [2, 2]},
                            out_shape=(2, 4, 1)),
            s2103[:, 1:9:2, 2:8:2])
        assert np.array_equal(
            _exec_single_op(rt, "Slice", {"x": s2103},
                            weights={"st": np.array([1], np.float32),
                                     "en": np.array([9], np.float32),
                                     "ax": np.array([1], np.float32),
                                     "sp": np.array([2], np.float32)},
                            out_shape=(2, 4, 3)),
            s2103[:, 1:9:2, :])
        e21 = np.array([[1.0], [2.0]], np.float32)
        assert np.array_equal(
            _exec_single_op(rt, "Expand", {"x": e21},
                            weights={"shape": np.array([2, 3], np.float32)},
                            out_shape=(2, 3)),
            np.broadcast_to(e21, (2, 3)))
        assert np.array_equal(
            _exec_single_op(rt, "Tile", {"x": np.array([1, 2], np.float32)},
                            weights={"reps": np.array([2, 3], np.float32)},
                            out_shape=(2, 6)),
            np.tile(np.array([1, 2], np.float32), [2, 3]))
        p23 = np.arange(6, dtype=np.float32).reshape(2, 3)
        assert np.array_equal(
            _exec_single_op(rt, "Pad", {"x": p23},
                            attrs={"pads": [1, 0, 0, 2], "mode": "constant", "value": 5.0},
                            out_shape=(3, 5)),
            np.pad(p23, ((1, 0), (0, 2)), constant_values=5.0))
        emb = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
        idx = np.array([[4, 0, 2]], np.float32)
        assert np.array_equal(
            _exec_single_op(rt, "Gather", {"w": emb}, weights={"i": idx},
                            attrs={"axis": 0, "batch_dims": 0}, out_shape=(1, 3, 4)),
            emb[idx.astype(np.int64)])
        gd = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
        gi = np.array([[0, 2], [3, 1], [2, 0]], np.float32)
        assert np.array_equal(
            _exec_single_op(rt, "GatherElements", {"d": gd}, weights={"i": gi},
                            attrs={"axis": 1}, out_shape=(3, 2)),
            np.take_along_axis(gd, gi.astype(np.int64), axis=1))
        y = _exec_single_op(rt, "Cast", {"x": np.array([2.0, 0.0, 4.0], np.float32)},
                            attrs={"to": 6}, out_shape=(3,))
        assert y.dtype == np.int32 and np.array_equal(y, np.array([2, 0, 4]))

        # 参数化激活非标准参数走已有零编译算子通用分解，不再显式拒绝
        xs = _f32(rng.standard_normal((2, 3, 70)) * 1.5)
        param_cases = [
            ("LeakyRelu", {"alpha": 0.2},
             np.where(xs > 0, xs, 0.2 * xs)),
            ("Elu", {"alpha": 0.5},
             np.where(xs > 0, xs, 0.5 * np.expm1(xs))),
            ("Selu", {"alpha": 1.2, "gamma": 1.3},
             1.3 * np.where(xs > 0, xs, 1.2 * np.expm1(xs))),
            ("HardSigmoid", {"alpha": 0.2, "beta": 0.3},
             np.clip(xs * 0.2 + 0.3, 0.0, 1.0)),
        ]
        for op, attrs, ref in param_cases:
            y = _exec_single_op(rt, op, {"x": xs}, attrs=attrs)
            assert y.shape == xs.shape, (op, attrs)
            assert np.all(np.isfinite(y)), (op, attrs)
            assert float(np.abs(y - ref).max()) < 5e-3, (op, attrs)

        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["graphs_loaded"] <= len(json.load(open(
            os.path.join(KDIR, "manifest.json"), encoding="utf-8"))["kernels"])
    finally:
        rt.close()


def test_batched_attention_zero_compile():
    """多头注意力核心链：batched MatMul + Transpose/Reshape + Softmax 零编译。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(515)
    B, T, D, H, DH = 1, 2, 8, 2, 4
    x = _f32(rng.standard_normal((B, T, D)))
    w = {
        "wq": _f32(rng.standard_normal((D, D)) * 0.2),
        "wk": _f32(rng.standard_normal((D, D)) * 0.2),
        "wv": _f32(rng.standard_normal((D, D)) * 0.2),
    }
    gb = GraphBuilder("batched_attn")

    def op(t, ins, outs, out_shape, **attrs):
        gb.set_shape(outs[0], tuple(out_shape), "float32")
        gb.add_op(t, ins, outs, **attrs)

    gb.add_input("x", (B, T, D), "float32")
    for n in ("q", "k", "v"):
        op("MatMul", ["x", f"w{n}"], [f"{n}0"], (B, T, D))
        op("Reshape", [f"{n}0"], [f"{n}1"], (B, T, H, DH), shape=[B, T, H, DH])
        op("Transpose", [f"{n}1"], [f"{n}h"], (B, H, T, DH), perm=[0, 2, 1, 3])
    op("Transpose", ["kh"], ["kt"], (B, H, DH, T), perm=[0, 1, 3, 2])
    op("MatMul", ["qh", "kt"], ["sc0"], (B, H, T, T))
    op("Softmax", ["sc0"], ["p"], (B, H, T, T), axis=-1)
    op("MatMul", ["p", "vh"], ["c0"], (B, H, T, DH))
    op("Transpose", ["c0"], ["c1"], (B, T, H, DH), perm=[0, 2, 1, 3])
    op("Reshape", ["c1"], ["y"], (B, T, D), shape=[B, T, D])
    gb.add_output("y", (B, T, D), "float32")
    g = gb.build()
    g.weights.update(w)

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        y = rt.execute(g, {"x": x})["y"]
        ref = _ref_batched_attention(x, w, B, T, D, H, DH)
        assert y.shape == (B, T, D)
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 8e-3
        st = rt.stats()
        assert st["compile_calls"] == 0
        # 宽度 2 的 Softmax 未命中固定宽度内核，Z9-1 起走 host f32 快速路径
        # （零 NPU softmax 命令）；整个图只剩 QKV 投影/上下文 linear 与 bmm 内核。
        assert st["per_kind"], st
        assert all((k.startswith("linear") or k.startswith("bmm"))
                   and v > 0 for k, v in st["per_kind"].items()), st
    finally:
        rt.close()


def _ref_batched_attention(x, w, B, T, D, H, DH):
    x64 = x.astype(np.float64)
    proj = {n: x64 @ w[f"w{n}"].astype(np.float64) for n in ("q", "k", "v")}
    split = {n: v.reshape(B, T, H, DH).transpose(0, 2, 1, 3) for n, v in proj.items()}
    sc = split["q"] @ split["k"].transpose(0, 1, 3, 2)
    p = _ref_softmax(sc, axis=-1)
    ctx = (p @ split["v"]).transpose(0, 2, 1, 3).reshape(B, T, D)
    return ctx.astype(np.float32)


def test_conv2d_zero_compile():
    """Conv2D：普通/stride+pad/非对称 pad+dilation/depthwise/grouped 零编译对拍。"""
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(909)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    cases = [
        ("std_s2_p1", (2, 4, 7, 6), (8, 4, 3, 3), 1, [2, 2], [1, 1, 1, 1], [1, 1]),
        ("asym_pad_dil2", (1, 3, 8, 8), (5, 3, 3, 3), 1, [1, 1], [1, 2, 0, 1], [2, 1]),
        ("depthwise", (1, 4, 6, 5), (4, 1, 3, 3), 4, [1, 1], [1, 1, 1, 1], [1, 1]),
        ("group2", (2, 6, 5, 5), (4, 3, 3, 3), 2, [1, 1], [0, 0, 0, 0], [1, 1]),
    ]
    try:
        for name, xs, ws, group, strides, pads, dils in cases:
            x = _f32(rng.standard_normal(xs))
            w = _f32(rng.standard_normal(ws) * 0.2)
            b = _f32(rng.standard_normal(ws[0]) * 0.1)
            xt, wt, bt = torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b)
            sym = pads[0] == pads[2] and pads[1] == pads[3]
            xin = xt if sym else F.pad(xt, (pads[1], pads[3], pads[0], pads[2]))
            torch_pad = (pads[0], pads[1]) if sym else 0
            ref = F.conv2d(xin, wt, bt, stride=strides, padding=torch_pad,
                           dilation=dils, groups=group).numpy()
            attrs = {"strides": strides, "pads": pads, "dilations": dils,
                     "group": group, "kernel_shape": [ws[2], ws[3]],
                     "auto_pad": "NOTSET"}
            gb = GraphBuilder(f"conv_{name}")
            gb.add_input("x", x.shape, "float32")
            gb.add_weight("w", w)
            gb.add_weight("b", b)
            gb.set_shape("y", tuple(ref.shape), "float32")
            gb.add_op("Conv", ["x", "w", "b"], ["y"], **attrs)
            gb.add_output("y", tuple(ref.shape), "float32")
            g = gb.build()
            g.weights.update({"w": w, "b": b})
            y = rt.execute(g, {"x": x})["y"]
            assert y.shape == ref.shape, name
            assert _cos(y, ref) > 0.9999, name
            assert float(np.abs(y - ref).max()) < 5e-3, name
            assert rt.stats()["compile_calls"] == 0
        pk = rt.stats()["per_kind"]
        assert any(k.startswith("linear") and v > 0 for k, v in pk.items())
    finally:
        rt.close()


def test_pooling_zero_compile():
    """MaxPool/AveragePool/GlobalAveragePool/GlobalMaxPool 零编译对拍。"""
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(719)
    x = _f32(rng.standard_normal((2, 3, 7, 6)))
    rt = ZeroCompileRuntime(kernel_dir=KDIR)

    def run(op, attrs, out_shape):
        gb = GraphBuilder(f"pool_{op}")
        gb.add_input("x", x.shape, "float32")
        gb.set_shape("y", out_shape, "float32")
        gb.add_op(op, ["x"], ["y"], **attrs)
        gb.add_output("y", out_shape, "float32")
        return rt.execute(gb.build(), {"x": x})["y"]

    try:
        xt = torch.from_numpy(x)
        for name, spec, attrs in [
            ("max_p1", dict(kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
             {"kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1],
              "auto_pad": "NOTSET"}),
            ("max_dil2", dict(kernel_size=(2, 2), stride=(1, 1), padding=(1, 1), dilation=(2, 2)),
             {"kernel_shape": [2, 2], "strides": [1, 1], "pads": [1, 1, 1, 1],
              "dilations": [2, 2], "auto_pad": "NOTSET"}),
        ]:
            ref = F.max_pool2d(xt, **spec).numpy()
            y = run("MaxPool", attrs, ref.shape)
            assert y.shape == ref.shape, name
            assert float(np.abs(y - ref).max()) < 3e-3, name
        for name, spec, attrs in [
            ("avg_p1_incl", dict(kernel_size=(3, 3), stride=(2, 2), padding=(1, 1),
                                 count_include_pad=True),
             {"kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1],
              "count_include_pad": 1, "auto_pad": "NOTSET"}),
            ("avg_p1_excl", dict(kernel_size=(3, 3), stride=(2, 2), padding=(1, 1),
                                 count_include_pad=False),
             {"kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1],
              "count_include_pad": 0, "auto_pad": "NOTSET"}),
        ]:
            ref = F.avg_pool2d(xt, **spec).numpy()
            y = run("AveragePool", attrs, ref.shape)
            assert y.shape == ref.shape, name
            assert float(np.abs(y - ref).max()) < 3e-3, name
        ref = F.adaptive_avg_pool2d(xt, (1, 1)).numpy()
        y = run("GlobalAveragePool", {"keep_dims": 1}, ref.shape)
        assert y.shape == ref.shape and float(np.abs(y - ref).max()) < 3e-3
        ref = F.max_pool2d(xt, kernel_size=(7, 6)).numpy()
        y = run("GlobalMaxPool", {"keep_dims": 1}, ref.shape)
        assert y.shape == ref.shape and float(np.abs(y - ref).max()) < 3e-3
        assert rt.stats()["compile_calls"] == 0
        pk = rt.stats()["per_kind"]
        assert (pk.get("reduce_max", 0) + pk.get("max", 0)
                + pk.get("reduce_max_mrow", 0)) > 0
    finally:
        rt.close()


def test_norm_mod_argmax_topk_trilu_scatter_zero_compile():
    """归一化/Mod/LogSoftmax/ArgMax/TopK/Trilu/ScatterND 零编译对拍。"""
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(421)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)

    def run_single(op, x, consts, attrs, out_shape):
        gb = GraphBuilder(op)
        gb.add_input("x", x.shape, "float32")
        for k, v in consts.items():
            gb.add_weight(k, np.asarray(v))
        gb.set_shape("y", out_shape, "float32")
        gb.add_op(op, ["x"] + list(consts.keys()), ["y"], **attrs)
        gb.add_output("y", out_shape, "float32")
        g = gb.build()
        g.weights.update({k: np.asarray(v) for k, v in consts.items()})
        return rt.execute(g, {"x": x})["y"]

    try:
        x = _f32(rng.standard_normal((2, 5, 7)))
        for axis in (1, -1):
            y = run_single("LogSoftmax", x, {}, {"axis": axis}, x.shape)
            ref = F.log_softmax(torch.from_numpy(x), dim=axis).numpy()
            assert float(np.abs(y - ref).max()) < 5e-3
        for axis in (1, -1):
            for keep in (0, 1):
                y = run_single("ArgMax", x, {}, {"axis": axis, "keepdims": keep}, x.shape)
                ref = torch.argmax(torch.from_numpy(x), dim=axis, keepdim=bool(keep)).numpy()
                assert y.shape == ref.shape
                assert np.array_equal(y.astype(np.int64), ref)

        xt = _f32(rng.standard_normal((2, 6)))
        gb = GraphBuilder("topk")
        gb.add_input("x", xt.shape, "float32")
        gb.set_shape("v", (2, 3), "float32")
        gb.set_shape("i", (2, 3), "int32")
        gb.add_op("TopK", ["x", "k"], ["v", "i"], axis=-1, largest=1, sorted=1)
        gb.add_output("v", (2, 3), "float32")
        gb.add_output("i", (2, 3), "int32")
        g = gb.build()
        g.weights["k"] = np.asarray(3, np.int64)
        out = rt.execute(g, {"x": xt})
        rv, ri = torch.topk(torch.from_numpy(xt), 3, dim=-1)
        assert float(np.abs(out["v"] - rv.numpy()).max()) < 1e-5
        assert np.array_equal(out["i"].astype(np.int64), ri.numpy())

        a = np.array([[-5.5, 5.5, -5.5, 5.5]], np.float32)
        b = np.array([[2.0, 2.0, -2.0, -2.0]], np.float32)
        for fmod in (0, 1):
            gb = GraphBuilder("mod")
            gb.add_input("x", a.shape, "float32")
            gb.set_shape("y", a.shape, "float32")
            gb.add_op("Mod", ["x", "b"], ["y"], fmod=fmod)
            gb.add_output("y", a.shape, "float32")
            g = gb.build()
            g.weights["b"] = b
            y = rt.execute(g, {"x": a})["y"]
            ref = np.fmod(a, b) if fmod else np.remainder(a, b)
            assert float(np.abs(y - ref).max()) < 1e-5

        xt = _f32(rng.standard_normal((2, 4, 4)))
        kk = np.asarray(1, np.int64)
        for up in (0, 1):
            y = run_single("Trilu", xt, {"k": kk}, {"upper": up}, xt.shape)
            ref = (torch.triu(torch.from_numpy(xt), diagonal=1).numpy() if up
                   else torch.tril(torch.from_numpy(xt), diagonal=1).numpy())
            assert float(np.abs(y - ref).max()) < 1e-6

        xz = np.zeros((4, 3), np.float32)
        idx = np.array([[1], [3]], np.int64)
        upd = np.array([[2., 3., 4.], [5., 6., 7.]], np.float32)
        gb = GraphBuilder("scatternd")
        gb.add_input("x", xz.shape, "float32")
        gb.set_shape("y", xz.shape, "float32")
        gb.add_op("ScatterND", ["x", "idx", "upd"], ["y"], axis=0)
        gb.add_output("y", xz.shape, "float32")
        g = gb.build()
        g.weights.update({"idx": idx, "upd": upd})
        y = rt.execute(g, {"x": xz})["y"]
        ref = xz.copy()
        ref[1] = upd[0]
        ref[3] = upd[1]
        assert float(np.abs(y - ref).max()) < 1e-6

        # BatchNorm / GroupNorm / InstanceNorm
        xb = _f32(rng.standard_normal((2, 4, 5, 6)))
        c = 4
        bn_params = {k: v.astype(np.float32) for k, v in {
            "w": rng.standard_normal(c),
            "b": rng.standard_normal(c),
            "mean": rng.standard_normal(c),
            "var": np.abs(rng.standard_normal(c)) + 0.1,
        }.items()}
        gb = GraphBuilder("bn")
        gb.add_input("x", xb.shape, "float32")
        for n, v in bn_params.items():
            gb.add_weight(n, v)
        gb.set_shape("y", xb.shape, "float32")
        gb.add_op("BatchNormalization", ["x", "w", "b", "mean", "var"], ["y"],
                  epsilon=1e-5)
        gb.add_output("y", xb.shape, "float32")
        g = gb.build()
        g.weights.update(bn_params)
        y = rt.execute(g, {"x": xb})["y"]
        sh = (1, c, 1, 1)
        ref = ((xb - bn_params["mean"].reshape(sh))
               / np.sqrt(bn_params["var"].reshape(sh) + 1e-5)
               * bn_params["w"].reshape(sh) + bn_params["b"].reshape(sh))
        assert float(np.abs(y - ref).max()) < 1.5e-2

        xg = _f32(rng.standard_normal((2, 4, 3, 5)))
        w4 = _f32(rng.standard_normal(c))
        b4 = _f32(rng.standard_normal(c))
        for opname, attrs, ref_fn in [
            ("GroupNormalization", {"num_groups": 2, "epsilon": 1e-5},
             lambda: F.group_norm(torch.from_numpy(xg), 2,
                                  torch.from_numpy(w4), torch.from_numpy(b4), 1e-5).numpy()),
            ("InstanceNormalization", {"epsilon": 1e-5},
             lambda: F.instance_norm(torch.from_numpy(xg), weight=torch.from_numpy(w4),
                                     bias=torch.from_numpy(b4), eps=1e-5).numpy()),
        ]:
            gb = GraphBuilder(opname)
            gb.add_input("x", xg.shape, "float32")
            gb.add_weight("w", w4)
            gb.add_weight("b", b4)
            gb.set_shape("y", xg.shape, "float32")
            gb.add_op(opname, ["x", "w", "b"], ["y"], **attrs)
            gb.add_output("y", xg.shape, "float32")
            g = gb.build()
            g.weights.update({"w": w4, "b": b4})
            y = rt.execute(g, {"x": xg})["y"]
            assert float(np.abs(y - ref_fn()).max()) < 1e-2, opname
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_conv_transpose_and_resize_zero_compile():
    """ConvTranspose2D（含分组/stride/output_padding）与 Resize nearest/linear 对拍。"""
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(718)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for name, cin, cout, g, h, w, k, s, p, opad in [
            ("std", 3, 4, 1, 4, 5, 3, 2, 1, 1),
            ("nog", 2, 3, 1, 3, 4, 4, 2, 0, 0),
            ("depthwise", 4, 4, 4, 5, 4, 3, 1, 1, 0),
            ("group2", 4, 6, 2, 4, 4, 3, 2, 0, 0),
        ]:
            x = _f32(rng.standard_normal((1, cin, h, w)))
            wt = _f32(rng.standard_normal((cin, cout // g, k, k)) * 0.2)
            ref = F.conv_transpose2d(torch.from_numpy(x), torch.from_numpy(wt),
                                     stride=s, padding=p, output_padding=opad,
                                     groups=g).numpy()
            attrs = {"strides": [s, s], "pads_begin": [p, p], "pads_end": [p, p],
                     "dilations": [1, 1], "group": g, "auto_pad": "explicit"}
            if opad:
                attrs["output_padding"] = [opad, opad]
            gb = GraphBuilder(f"ct_{name}")
            gb.add_input("x", x.shape, "float32")
            gb.add_weight("w", wt)
            gb.set_shape("y", tuple(ref.shape), "float32")
            gb.add_op("ConvTranspose", ["x", "w"], ["y"], **attrs)
            gb.add_output("y", tuple(ref.shape), "float32")
            g = gb.build()
            g.weights["w"] = wt
            y = rt.execute(g, {"x": x})["y"]
            assert y.shape == ref.shape, name
            assert float(np.abs(y - ref).max()) < 5e-3, name

        x = _f32(rng.standard_normal((1, 2, 3, 4)))
        for name, out_shape, attrs, mode in [
            ("nearest2x", (1, 2, 6, 8),
             {"mode": "nearest", "coordinate_transformation_mode": "asymmetric",
              "nearest_mode": "floor"}, "nearest"),
            ("nearest_exact", (1, 2, 5, 7),
             {"mode": "nearest", "coordinate_transformation_mode": "tf_half_pixel_for_nn",
              "nearest_mode": "floor"}, "nearest-exact"),
            ("bilinear_odd", (1, 2, 5, 7),
             {"mode": "linear", "coordinate_transformation_mode": "half_pixel",
              "nearest_mode": "round_prefer_floor"}, "bilinear"),
            ("bilinear_align", (1, 2, 5, 7),
             {"mode": "linear", "coordinate_transformation_mode": "align_corners",
              "nearest_mode": "round_prefer_floor"}, "bilinear"),
        ]:
            scales = np.asarray([out_shape[d] / x.shape[d] for d in range(4)], np.float32)
            gb = GraphBuilder(f"rz_{name}")
            gb.add_input("x", x.shape, "float32")
            gb.add_weight("sc", scales)
            gb.set_shape("y", out_shape, "float32")
            gb.add_op("Resize", ["x", "sc"], ["y"], **attrs)
            gb.add_output("y", out_shape, "float32")
            g = gb.build()
            g.weights["sc"] = scales
            y = rt.execute(g, {"x": x})["y"]
            kw = {"align_corners": attrs["coordinate_transformation_mode"] == "align_corners"} \
                if mode == "bilinear" else {}
            ref = F.interpolate(torch.from_numpy(x), size=out_shape[2:], mode=mode, **kw).numpy()
            assert y.shape == ref.shape, name
            assert float(np.abs(y - ref).max()) < 4e-3, name
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_isolated_process_never_imports_vcl():
    code = r"""
import json, sys, numpy as np
sys.path.insert(0, r"%s")
from npux.zero_runtime import ZeroCompileRuntime
from npux.ir import GraphBuilder
rt = ZeroCompileRuntime(kernel_dir=r"%s")
gb = GraphBuilder("iso_tiny")
gb.add_input("x", (1, 32), "float32")
gb.set_shape("h", (1, 64), "float32"); gb.add_op("MatMul", ["x", "w"], ["h"])
gb.set_shape("a", (1, 64), "float32"); gb.add_op("Add", ["h", "b"], ["a"])
gb.set_shape("y", (1, 64), "float32"); gb.add_op("Relu", ["a"], ["y"])
gb.add_output("y", (1, 64), "float32")
g = gb.build()
rng = np.random.default_rng(7)
x = rng.standard_normal((1, 32), dtype=np.float32)
w = rng.standard_normal((32, 64), dtype=np.float32)
b = rng.standard_normal(64, dtype=np.float32)
g.weights.update({"w": w, "b": b})
y = rt.execute(g, {"x": x})["y"]
ref = np.maximum(x @ w + b, 0)
cos = float((y.ravel() @ ref.ravel()) / (np.linalg.norm(y) * np.linalg.norm(ref) + 1e-12))
# 再跑一个任意宽度（96）LayerNorm + Softmax 图，覆盖 Z2 通用组合内核
gb2 = GraphBuilder("iso_norm")
gb2.add_input("x", (2, 96), "float32")
gb2.set_shape("ln", (2, 96), "float32")
gb2.add_op("LayerNormalization", ["x", "ls", "lb"], ["ln"], axis=1, epsilon=1e-5)
gb2.set_shape("p", (2, 96), "float32")
gb2.add_op("Softmax", ["ln"], ["p"], axis=1)
gb2.add_output("p", (2, 96), "float32")
g2 = gb2.build()
x2 = rng.standard_normal((2, 96), dtype=np.float32)
ls = np.full(96, 1.0, np.float32)
lb = np.zeros(96, np.float32)
g2.weights.update({"ls": ls, "lb": lb})
p = rt.execute(g2, {"x": x2})["p"]
mu = x2.mean(1, keepdims=True)
var = ((x2 - mu) ** 2).mean(1, keepdims=True)
x2_ln = (x2 - mu) / np.sqrt(var + 1e-5)
ref2 = np.exp(x2_ln - x2_ln.max(1, keepdims=True))
ref2 = ref2 / ref2.sum(1, keepdims=True)
cos2 = float((p.ravel() @ ref2.ravel()) / (np.linalg.norm(p) * np.linalg.norm(ref2) + 1e-12))
st = rt.stats()
print(json.dumps({
    "vcl_loaded": "npux.vcl" in sys.modules,
    "compiler_loaded": any(k in sys.modules for k in ("npux.vcl", "npux.backends.npu")),
    "compile_calls": st["compile_calls"],
    "kernel_calls": st["kernel_calls"],
    "cos": cos,
    "cos_norm96": cos2,
}))
rt.close()
""" % (ROOT, KDIR)
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    cp = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                        capture_output=True, text=True, timeout=120)
    assert cp.returncode == 0, cp.stderr
    rec = json.loads(cp.stdout.strip().splitlines()[-1])
    assert rec["vcl_loaded"] is False
    assert rec["compiler_loaded"] is False
    assert rec["compile_calls"] == 0
    assert rec["kernel_calls"] > 0
    assert rec["cos"] > 0.9999
    assert rec["cos_norm96"] > 0.9999

def test_zero_compile_backend_and_diagnostics():
    """Z2-3：ZeroCompileBackend 适配层、编译句柄与覆盖诊断。"""
    from npux.zero_runtime import (
        ZeroCompileBackend, ZeroCompiledGraph, diagnose_graph,
    )

    g, x, w = _build_unseen_graph_a(seed=31415)
    ref = _ref_a(x, w)
    diag = diagnose_graph(g)
    assert diag["all_supported"] is True
    assert diag["coverage"] == 1.0
    assert diag["total_ops"] == 11
    assert set(diag["supported_ops"]) == {
        "MatMul", "Add", "Silu", "Relu",
    }
    assert diag["unsupported_ops"] == []

    backend = ZeroCompileBackend(kernel_dir=KDIR)
    assert backend.available() is True
    assert backend.can_execute() is True
    assert backend.supports("MatMul") is True
    assert backend.supports("Softplus") is False
    cg = backend.compile(g)
    assert isinstance(cg, ZeroCompiledGraph)
    assert cg.backend == "zero"
    assert cg.inputs == ["x"]
    assert cg.outputs == ["y"]
    y = cg.run({"x": x})["y"]
    assert y.shape == ref.shape
    assert _cos(y, ref) > 0.9999
    assert float(np.abs(y - ref).max()) < 5e-3
    st = backend.stats()
    assert st["compile_calls"] == 0
    assert st["kernel_calls"] > 0
    assert st["graphs_loaded"] > 0
    backend.close()

    # 未覆盖算子诊断：不静默通过，明确列出缺口
    from npux.ir import GraphBuilder
    gb = GraphBuilder("diag_unsupported")
    gb.add_input("x", (1, 64), "float32")
    gb.set_shape("y", (1, 64), "float32")
    gb.add_op("Softplus", ["x"], ["y"])
    gb.add_output("y", (1, 64), "float32")
    bad = diagnose_graph(gb.build())
    assert bad["all_supported"] is False
    assert bad["unsupported_ops"] == ["Softplus"]
    assert bad["unsupported_op_counts"] == {"Softplus": 1}
    assert bad["coverage"] == 0.0


def test_engine_zero_path_and_coverage():
    """Z2-3：Engine(enable=('zero','cpu')) 整图走零编译后端。"""
    from npux.engine import Engine

    g, x, w = _build_unseen_graph_a(seed=2718)
    ref = _ref_a(x, w)
    eng = Engine(enable=("zero", "cpu"))
    cov = eng.coverage(g)
    assert cov["executable_ratio"] == 1.0
    assert "zero" in cov["executable_backends"]
    assert cov["unsupported"] == []
    cg = eng.compile(g)
    assert getattr(cg, "backend", None) == "zero"
    out = cg.run({"x": x})["y"]
    assert _cos(out, ref) > 0.9999
    assert float(np.abs(out - ref).max()) < 5e-3
    st = cg.stats()
    assert st["compile_calls"] == 0
    cg.close()


def test_nf_load_zero_compile_path(tmp_path):
    """Z2-3：nf.load(..., zero_compile=True) 首次运行不编译并给出覆盖诊断。"""
    import npux as nf
    from npux.formats import safetensors_fmt

    rng = np.random.default_rng(11)
    H, HEADS, I, LAY = 32, 2, 64, 1
    sd = {}
    p = "L0."
    for n in ("q", "k", "v", "o"):
        sd[p + f"attn.{n}.weight"] = _f32(rng.standard_normal((H, H)) * 0.1)
        sd[p + f"attn.{n}.bias"] = np.zeros(H, np.float32)
    for ln in ("ln1", "ln2"):
        sd[p + ln + ".weight"] = np.ones(H, np.float32)
        sd[p + ln + ".bias"] = np.zeros(H, np.float32)
    sd[p + "ff1.weight"] = _f32(rng.standard_normal((I, H)) * 0.1)
    sd[p + "ff1.bias"] = np.zeros(I, np.float32)
    sd[p + "ff2.weight"] = _f32(rng.standard_normal((H, I)) * 0.1)
    sd[p + "ff2.bias"] = np.zeros(H, np.float32)
    st_path = str(tmp_path / "tiny_bert.safetensors")
    safetensors_fmt.save(st_path, sd)
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "bert", "hidden_size": H, "num_hidden_layers": LAY,
        "num_attention_heads": HEADS, "intermediate_size": I,
        "layer_norm_eps": 1e-12,
    }), encoding="utf-8")

    x = _f32(rng.standard_normal((1, 16, H)))
    ref = nf.load(st_path, device="cpu", buckets=[16]).run({"hidden": x})
    model = nf.load(st_path, zero_compile=True, buckets=[16])
    out = model.run({"hidden": x})
    kref, kout = list(ref)[0], list(out)[0]
    assert out[kout].shape == (1, 16, H)
    assert _cos(out[kout], ref[kref]) > 0.9999
    assert float(np.abs(out[kout] - ref[kref]).max()) < 6e-3
    summary = model.summary()
    assert summary["zero_compile"] is True
    assert summary["stats"]["compiles"] == 0
    assert summary["stats"]["zero_loads"] == 1
    zr = summary["zero_runtime"]
    assert zr["compile_calls"] == 0
    assert zr["kernel_calls"] > 0
    cov = zr["coverage"]["16"]
    assert cov["all_supported"] is True
    assert cov["coverage"] == 1.0
    assert cov["unsupported_ops"] == []


def test_torch_export_runner_zero_compile_path():
    """Z2-3：TorchExportRunner(zero_compile=True) 首次运行零编译 + 段级诊断。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from npux.frontend.torch_export import TorchExportRunner

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 96)
            self.ln = nn.LayerNorm(96)
            self.fc2 = nn.Linear(96, 32)

        def forward(self, x):
            h = F.silu(self.fc1(x))
            h = self.ln(h)
            return F.softmax(self.fc2(h), dim=-1)

    torch.manual_seed(42)
    mod = Tiny().eval()
    x = torch.randn(8, 64)
    with torch.no_grad():
        ref = mod(x)
    runner = TorchExportRunner.from_module(mod, (x,), zero_compile=True, strict=False)
    assert runner.degraded is False
    assert runner.compile_errors == {}
    with torch.no_grad():
        out = runner.run(x)
        out2 = runner.run(x)
    assert out.shape == ref.shape
    assert _cos(out.detach().numpy(), ref.detach().numpy()) > 0.9999
    assert float((out - ref).abs().max()) < 3e-3
    assert float((out - out2).abs().max()) == 0.0
    summary = runner.summary()
    assert summary["zero_compile"] is True
    zr = summary["zero_runtime"]
    assert zr["compile_calls"] == 0
    # 同进程全量回归前序用例可能已加载过 npux.vcl，隔离性由独立子进程用例验证
    assert isinstance(zr["vcl_loaded"], bool)
    assert zr["coverage"] == 1.0
    assert zr["covered_segments"] == 1
    assert zr["zero_segments"] == 1
    assert zr["fallback_segments"] == []
    assert zr["kernel_calls"] > 0
    assert summary["segments"][0]["fallback_reasons"] in ({}, None) or summary["segments"][0]["fallback_reasons"] == {}
    assert runner.last_trace and runner.last_trace[0]["backend"] == "zero"
    assert runner.last_trace[0]["kind"] == "npu"
    runner.close()


def test_torch_export_runner_owns_backend_close_zero_compile():
    """Z4-27：from_module 内部创建的 zero backend 随 runner.close() 释放；显式 backend 不代管。"""
    import torch
    import torch.nn as nn
    from npux.frontend.torch_export import TorchExportRunner
    from npux.zero_runtime import ZeroCompileBackend

    mod = nn.Sequential(nn.Linear(32, 16)).eval()
    x = torch.randn(4, 32)
    runner = TorchExportRunner.from_module(mod, (x,), zero_compile=True, strict=False)
    assert runner.degraded is False
    assert runner._owns_backend is True
    calls = []
    orig_close = runner.backend.close

    def spy_close():
        calls.append(1)
        return orig_close()

    runner.backend.close = spy_close
    runner.close()
    assert calls == [1]

    backend = ZeroCompileBackend(kernel_dir=KDIR)
    ext_calls = []
    orig_ext_close = backend.close
    backend.close = lambda: (ext_calls.append(1), orig_ext_close())[1]
    runner2 = TorchExportRunner.from_module(
        mod, (x,), backend=backend, zero_compile=True, strict=False
    )
    assert runner2._owns_backend is False
    runner2.close()
    assert ext_calls == []
    backend.close()

    class EagerOnly(nn.Module):
        def forward(self, z):
            if z.sum().item() > 0:
                return z + 1
            return z - 1

    er = TorchExportRunner.from_module(EagerOnly().eval(), (x,), zero_compile=True, strict=False)
    assert er.degraded is True
    assert er._owns_backend is True
    e_calls = []
    e_orig = er.backend.close
    er.backend.close = lambda: (e_calls.append(1), e_orig())[1]
    er.close()
    assert e_calls == [1]


def test_zero_entry_paths_isolated_process_never_import_vcl():
    """Z2-3：Engine / nf.load / TorchExportRunner 零编译入口全链路不加载 VCL。"""
    code = r"""
import json, os, sys, tempfile
import numpy as np
sys.path.insert(0, r"%s")

# 1) nf.load(zero_compile=True)
import npux as nf
from npux.formats import safetensors_fmt
H, HEADS, I = 32, 2, 64
rng = np.random.default_rng(5)
sd = {}
p = "L0."
for n in ("q", "k", "v", "o"):
    sd[p + f"attn.{n}.weight"] = (rng.standard_normal((H, H)) * 0.1).astype(np.float32)
    sd[p + f"attn.{n}.bias"] = np.zeros(H, np.float32)
for ln in ("ln1", "ln2"):
    sd[p + ln + ".weight"] = np.ones(H, np.float32)
    sd[p + ln + ".bias"] = np.zeros(H, np.float32)
sd[p + "ff1.weight"] = (rng.standard_normal((I, H)) * 0.1).astype(np.float32)
sd[p + "ff1.bias"] = np.zeros(I, np.float32)
sd[p + "ff2.weight"] = (rng.standard_normal((H, I)) * 0.1).astype(np.float32)
sd[p + "ff2.bias"] = np.zeros(H, np.float32)
d = tempfile.mkdtemp(prefix="npux_z23_iso_")
st = os.path.join(d, "t.safetensors")
safetensors_fmt.save(st, sd)
json.dump({"model_type": "bert", "hidden_size": H, "num_hidden_layers": 1,
           "num_attention_heads": HEADS, "intermediate_size": I,
           "layer_norm_eps": 1e-12}, open(os.path.join(d, "config.json"), "w"))
m = nf.load(st, zero_compile=True, buckets=[16])
x = rng.standard_normal((1, 16, H)).astype(np.float32)
m.run({"hidden": x})

# 2) Engine(enable=("zero", "cpu"))
from npux.engine import Engine
from npux.ir import GraphBuilder
gb = GraphBuilder("iso_engine")
gb.add_input("x", (1, 64), "float32")
gb.set_shape("y", (1, 64), "float32")
gb.add_op("Relu", ["x"], ["y"])
gb.add_output("y", (1, 64), "float32")
eng = Engine(enable=("zero", "cpu"))
cg = eng.compile(gb.build())
cg.run({"x": np.ones((1, 64), np.float32)})

# 3) TorchExportRunner(zero_compile=True)
import torch, torch.nn as nn
from npux.frontend.torch_export import TorchExportRunner
mod = nn.Sequential(nn.Linear(64, 64), nn.ReLU()).eval()
xt = torch.randn(2, 64)
r = TorchExportRunner.from_module(mod, (xt,), zero_compile=True, strict=False)
with torch.no_grad():
    r.run(xt)
s = r.summary()
zr = s.get("zero_runtime") or {}
print(json.dumps({
    "vcl_loaded": "npux.vcl" in sys.modules,
    "compiler_backend_loaded": "npux.backends.npu" in sys.modules,
    "loader_compile_calls": m.summary()["zero_runtime"]["compile_calls"],
    "runner_compile_calls": zr.get("compile_calls"),
    "runner_coverage": zr.get("coverage"),
    "runner_vcl": zr.get("vcl_loaded"),
}))
""" % ROOT
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    cp = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                        capture_output=True, text=True, timeout=180)
    assert cp.returncode == 0, cp.stderr
    rec = json.loads(cp.stdout.strip().splitlines()[-1])
    assert rec["vcl_loaded"] is False
    assert rec["compiler_backend_loaded"] is False
    assert rec["loader_compile_calls"] == 0
    assert rec["runner_compile_calls"] == 0
    assert rec["runner_coverage"] == 1.0
    assert rec["runner_vcl"] is False


def test_conv_bn_relu_and_add_relu_fusion_zero_compile():
    """Z3：Conv->BN->Relu 折叠进卷积（含跨 K tile 的最后一块融合 ReLU）与 Add->Relu 融合。"""
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261220)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        cases = [
            ("small_c4_o8", (1, 4, 6, 6), (8, 4, 3, 3)),
            ("multi_k_c32_o64", (1, 32, 6, 6), (64, 32, 3, 3)),  # K=288 -> 2 个 K tile
        ]
        for name, xs, ws in cases:
            o = ws[0]
            x = _f32(rng.standard_normal(xs))
            w = _f32(rng.standard_normal(ws) * 0.12)
            b = _f32(rng.standard_normal(o) * 0.05)
            scale = _f32(rng.uniform(0.5, 1.5, o))
            bias_bn = _f32(rng.standard_normal(o) * 0.05)
            mean = _f32(rng.standard_normal(o) * 0.1)
            var = _f32(np.concatenate([np.full(2, 1e-8), rng.uniform(0.05, 1.5, o - 2)]))
            ref = F.relu(F.batch_norm(
                F.conv2d(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b), padding=1),
                torch.from_numpy(mean), torch.from_numpy(var), torch.from_numpy(scale),
                torch.from_numpy(bias_bn), training=False, eps=1e-5)).numpy()
            outs = tuple(ref.shape)
            gb = GraphBuilder(f"conv_bn_relu_{name}")
            gb.add_input("x", xs, "float32")
            gb.add_weight("w", w); gb.add_weight("b", b)
            gb.add_weight("s", scale); gb.add_weight("bb", bias_bn)
            gb.add_weight("mean", mean); gb.add_weight("var", var)
            gb.set_shape("c", outs, "float32")
            gb.add_op("Conv", ["x", "w", "b"], ["c"], strides=[1, 1], pads=[1, 1, 1, 1],
                      dilations=[1, 1], group=1, kernel_shape=[3, 3], auto_pad="NOTSET")
            gb.set_shape("bn", outs, "float32")
            gb.add_op("BatchNormalization", ["c", "s", "bb", "mean", "var"], ["bn"], epsilon=1e-5)
            gb.set_shape("y", outs, "float32")
            gb.add_op("Relu", ["bn"], ["y"])
            gb.add_output("y", outs, "float32")
            g = gb.build()
            g.weights.update({"w": w, "b": b, "s": scale, "bb": bias_bn, "mean": mean, "var": var})
            y = rt.execute(g, {"x": x})["y"]
            assert y.shape == ref.shape, name
            assert _cos(y, ref) > 0.9999, name
            # NPU 内部近似 f16 精度；近零方差通道输出幅值很大，用相对 L2 误差判断
            rel_err = float(np.linalg.norm(y - ref) / (np.linalg.norm(ref) + 1e-6))
            assert rel_err < 5e-3, (name, rel_err)
        pk = rt.stats()["per_kind"]
        assert any(k.startswith("linear") and k.endswith("_relu") and v > 0
                   for k, v in pk.items())
        # Conv->BN 折叠后不应再产生独立的 BN 仿射命令
        assert pk.get("affine_wide", 0) == 0 and pk.get("affine_relu", 0) == 0

        # Add -> Relu 融合
        a = _f32(rng.standard_normal((2, 16, 40, 40)))
        b = _f32(rng.standard_normal((2, 16, 40, 40)))
        ref2 = np.maximum(a + b, 0.0)
        gb = GraphBuilder("add_relu_fused")
        gb.add_input("a", a.shape, "float32"); gb.add_input("b", b.shape, "float32")
        gb.set_shape("h", a.shape, "float32"); gb.add_op("Add", ["a", "b"], ["h"])
        gb.set_shape("y", a.shape, "float32"); gb.add_op("Relu", ["h"], ["y"])
        gb.add_output("y", a.shape, "float32")
        g2 = gb.build()
        y2 = rt.execute(g2, {"a": a, "b": b})["y"]
        assert _cos(y2, ref2) > 0.9999
        assert float(np.abs(y2 - ref2).max()) < 3e-3
        assert rt.stats()["per_kind"].get("add_relu", 0) > 0
        assert rt.stats()["compile_calls"] == 0

        # Z4-10 residual Add 融合：Conv 单消费者输出 + 等形 residual -> 残差并进
        # 卷积 linear 累加器，不再产生独立 add 内核命令（仍零编译）。
        x3 = _f32(rng.standard_normal((1, 4, 8, 8)))
        w3 = _f32(rng.standard_normal((8, 4, 3, 3)) * 0.12)
        b3 = _f32(rng.standard_normal(8) * 0.05)
        r3 = _f32(rng.standard_normal((1, 8, 8, 8)))
        ref3 = F.conv2d(torch.from_numpy(x3), torch.from_numpy(w3),
                        torch.from_numpy(b3), padding=1).numpy() + r3
        gb3 = GraphBuilder("conv_residual_add_fused")
        gb3.add_input("x", x3.shape, "float32")
        gb3.add_input("r", r3.shape, "float32")
        gb3.add_weight("w", w3); gb3.add_weight("b", b3)
        gb3.set_shape("c", ref3.shape, "float32")
        gb3.add_op("Conv", ["x", "w", "b"], ["c"], strides=[1, 1],
                   pads=[1, 1, 1, 1], dilations=[1, 1], group=1,
                   kernel_shape=[3, 3], auto_pad="NOTSET")
        gb3.set_shape("y", ref3.shape, "float32")
        gb3.add_op("Add", ["r", "c"], ["y"])
        gb3.add_output("y", ref3.shape, "float32")
        g3 = gb3.build()
        g3.weights.update({"w": w3, "b": b3})
        add_before = rt.stats()["per_kind"].get("add", 0)
        y3 = rt.execute(g3, {"x": x3, "r": r3})["y"]
        assert _cos(y3, ref3) > 0.9999
        assert float(np.abs(y3 - ref3).max()) < 3e-3
        assert rt.stats()["per_kind"].get("add", 0) == add_before
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_fused_silu_gelu_geglu_zero_compile():
    """Z4-6：SiLU(Sigmoid+Mul)、GELU tanh 8 算子链、GEGLU(Mul) 静态融合，首次运行零编译。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from npux.frontend.torch_export import TorchExportRunner

    class SiluMod(nn.Module):
        def forward(self, x):
            return F.silu(x)

    class GeluMod(nn.Module):
        def forward(self, x):
            return F.gelu(x, approximate="tanh")

    class GegluMod(nn.Module):
        def forward(self, x, y):
            return y * F.gelu(x, approximate="tanh")

    rng = np.random.default_rng(20261221)
    xs = torch.from_numpy(_f32(rng.standard_normal((3, 5, 7, 11))))
    ys = torch.from_numpy(_f32(rng.standard_normal((3, 5, 7, 11))))
    cases = [
        ("silu", SiluMod().eval(), (xs,), "silu", {"sigmoid", "mul"}),
        ("gelu_tanh", GeluMod().eval(), (xs,), "gelu_tanh", {"pow", "tanh", "mul", "add"}),
        ("geglu_tanh", GegluMod().eval(), (xs, ys), "geglu_tanh", {"gelu_tanh", "pow", "tanh", "mul", "add"}),
    ]
    for name, mod, args, expected, forbidden in cases:
        with torch.no_grad():
            ref = mod(*args).numpy()
        runner = TorchExportRunner.from_module(
            mod, args, zero_compile=True, strict=False, bucketing=False)
        try:
            out = runner.run(*args).numpy()
            assert out.shape == ref.shape, name
            assert _cos(out, ref) > 0.9999, name
            assert float(np.abs(out - ref).max()) < 5e-3, name
            summary = runner.summary()
            assert summary["zero_compile"] is True, name
            zr = summary["zero_runtime"]
            assert zr["compile_calls"] == 0, name
            pk = zr["per_kind"]
            assert pk.get(expected, 0) > 0, (name, pk)
            for bad in forbidden:
                assert pk.get(bad, 0) == 0, (name, bad, pk)
            # 重复执行结果完全一致、无新图加载
            out2 = runner.run(*args).numpy()
            assert float(np.abs(out - out2).max()) == 0.0, name
            assert runner.summary()["zero_runtime"]["graphs_loaded"] == zr["graphs_loaded"], name
        finally:
            runner.close()


def test_fused_wide_layernorm_zero_compile():
    """Z4-7：常见宽隐藏维 LayerNorm 单次融合内核（含多 128 行分块），其他宽度回退分解链。"""
    import torch
    import torch.nn as nn
    from npux.frontend.torch_export import TorchExportRunner

    rng = np.random.default_rng(20261222)
    mod = nn.LayerNorm(1280).eval()
    for shape in ((3, 5, 1280), (2, 80, 1280)):
        xs = torch.from_numpy(_f32(rng.standard_normal(shape)))
        with torch.no_grad():
            ref = mod(xs).numpy()
        runner = TorchExportRunner.from_module(
            mod, (xs,), zero_compile=True, strict=False, bucketing=False)
        try:
            out = runner.run(xs).numpy()
            assert out.shape == ref.shape
            assert _cos(out, ref) > 0.9999
            assert float(np.abs(out - ref).max()) < 0.015
            summary = runner.summary()
            assert summary["zero_compile"] is True
            zr = summary["zero_runtime"]
            assert zr["compile_calls"] == 0
            pk = zr["per_kind"]
            assert pk.get("layernorm_w1280", 0) > 0, pk
            assert pk.get("reduce_sum", 0) == 0, pk
        finally:
            runner.close()

    # 非桶宽度 100 → 分解链（任意宽度仍零编译）
    mod2 = nn.LayerNorm(100).eval()
    xs2 = torch.from_numpy(_f32(rng.standard_normal((4, 100))))
    with torch.no_grad():
        ref2 = mod2(xs2).numpy()
    runner2 = TorchExportRunner.from_module(
        mod2, (xs2,), zero_compile=True, strict=False, bucketing=False)
    try:
        out2 = runner2.run(xs2).numpy()
        assert _cos(out2, ref2) > 0.9999
        assert float(np.abs(out2 - ref2).max()) < 0.015
        pk2 = runner2.summary()["zero_runtime"]["per_kind"]
        assert pk2.get("layernorm_w100", 0) == 0
        assert pk2.get("layernorm_w1280", 0) == 0 and sum(pk2.values()) > 0
    finally:
        runner2.close()


def test_fused_groupnorm_zero_compile():
    """Z4-8：常见形状 GroupNorm 走单次融合内核，非桶形状回退分解链但仍零编译。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from npux.frontend.torch_export import TorchExportRunner

    rng = np.random.default_rng(20261223)

    class GNMod(nn.Module):
        def __init__(self, c, g, eps, shape):
            super().__init__()
            self.g = g
            self.eps = eps
            self.c = c
            self.scale = nn.Parameter(torch.from_numpy(_f32(rng.uniform(0.5, 1.5, c))))
            self.bias = nn.Parameter(torch.from_numpy(_f32(rng.standard_normal(c))))

        def forward(self, x):
            return F.group_norm(x, self.g, self.scale, self.bias, self.eps)

    # 桶命中 (1,512,8,8) g32 eps1e-6
    mod = GNMod(512, 32, 1e-6, (1, 512, 8, 8)).eval()
    xs = torch.from_numpy(_f32(rng.standard_normal((1, 512, 8, 8)) * 3.0))
    with torch.no_grad():
        ref = mod(xs).numpy()
    runner = TorchExportRunner.from_module(
        mod, (xs,), zero_compile=True, strict=False, bucketing=False)
    try:
        out = runner.run(xs).numpy()
        assert out.shape == ref.shape
        assert _cos(out, ref) > 0.9999
        assert float(np.abs(out - ref).max()) < 0.03
        zr = runner.summary()["zero_runtime"]
        assert zr["compile_calls"] == 0
        pk = zr["per_kind"]
        assert pk.get("groupnorm_n1_c512_h8_w8_g32_e1em06", 0) == 1, pk
        assert pk.get("reduce_sum", 0) == 0 and pk.get("sqrt", 0) == 0, pk
    finally:
        runner.close()

    # 非桶形状 (1,64,4,4) g8：回退分解链，仍零编译
    mod2 = GNMod(64, 8, 1e-6, (1, 64, 4, 4)).eval()
    xs2 = torch.from_numpy(_f32(rng.standard_normal((1, 64, 4, 4)) * 2.0))
    with torch.no_grad():
        ref2 = mod2(xs2).numpy()
    runner2 = TorchExportRunner.from_module(
        mod2, (xs2,), zero_compile=True, strict=False, bucketing=False)
    try:
        out2 = runner2.run(xs2).numpy()
        assert _cos(out2, ref2) > 0.9999
        assert float(np.abs(out2 - ref2).max()) < 0.03
        zr2 = runner2.summary()["zero_runtime"]
        assert zr2["compile_calls"] == 0
        pk2 = zr2["per_kind"]
        assert pk2.get("groupnorm_n1_c64_h4_w4_g8_e1em06", 0) == 0
        assert pk2.get("reduce_sum_mrow", 0) > 0, pk2
    finally:
        runner2.close()


    # GN -> SiLU 紧邻单内核融合（Z4-9）

    class GNSiluMod(nn.Module):
        def __init__(self, c, g, eps):
            super().__init__()
            self.g, self.eps = g, eps
            self.scale = nn.Parameter(torch.from_numpy(_f32(rng.uniform(0.5, 1.5, c))))
            self.bias = nn.Parameter(torch.from_numpy(_f32(rng.standard_normal(c))))

        def forward(self, x):
            return F.silu(F.group_norm(x, self.g, self.scale, self.bias, self.eps))

    mod3 = GNSiluMod(512, 32, 1e-6).eval()
    xs3 = torch.from_numpy(_f32(rng.standard_normal((1, 512, 8, 8)) * 3.0))
    with torch.no_grad():
        ref3 = mod3(xs3).numpy()
    runner3 = TorchExportRunner.from_module(
        mod3, (xs3,), zero_compile=True, strict=False, bucketing=False)
    try:
        out3 = runner3.run(xs3).numpy()
        assert _cos(out3, ref3) > 0.9999
        assert float(np.abs(out3 - ref3).max()) < 0.04
        zr3 = runner3.summary()["zero_runtime"]
        assert zr3["compile_calls"] == 0
        pk3 = zr3["per_kind"]
        assert pk3.get("groupnorm_silu_n1_c512_h8_w8_g32_e1em06", 0) == 1, pk3
        assert pk3.get("groupnorm_n1_c512_h8_w8_g32_e1em06", 0) == 0, pk3
        assert pk3.get("silu", 0) == 0, pk3
    finally:
        runner3.close()


def test_conv_bn_fold_weight_swap_and_cache_invalidation():
    """Conv+BN 折叠权重缓存：换权重数组即失效重算；原地改权重可手动清缓存。"""
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(31415)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        xs = (1, 3, 8, 8)
        x = _f32(rng.standard_normal(xs))

        def make_params(seed):
            r = np.random.default_rng(seed)
            w = _f32(r.standard_normal((4, 3, 3, 3)) * 0.2)
            b = _f32(r.standard_normal(4) * 0.05)
            s = _f32(r.uniform(0.5, 1.5, 4))
            bb = _f32(r.standard_normal(4) * 0.05)
            mean = _f32(r.standard_normal(4) * 0.1)
            var = _f32(r.uniform(0.1, 1.5, 4))
            return {"w": w, "b": b, "s": s, "bb": bb, "mean": mean, "var": var}

        w1 = make_params(1)
        w2 = make_params(2)
        gb = GraphBuilder("conv_bn_weight_swap")
        gb.add_input("x", xs, "float32")
        for n in ("w", "b", "s", "bb", "mean", "var"):
            gb.add_weight(n, w1[n])
        gb.set_shape("c", xs, "float32")
        gb.add_op("Conv", ["x", "w", "b"], ["c"], strides=[1, 1], pads=[1, 1, 1, 1],
                  dilations=[1, 1], group=1, kernel_shape=[3, 3], auto_pad="NOTSET")
        gb.set_shape("bn", xs, "float32")
        gb.add_op("BatchNormalization", ["c", "s", "bb", "mean", "var"], ["bn"], epsilon=1e-5)
        gb.set_shape("y", xs, "float32")
        gb.add_op("Relu", ["bn"], ["y"])
        gb.add_output("y", xs, "float32")
        g = gb.build()
        g.weights.update(w1)

        def ref(p):
            return F.relu(F.batch_norm(
                F.conv2d(torch.from_numpy(x), torch.from_numpy(p["w"]),
                         torch.from_numpy(p["b"]), padding=1),
                torch.from_numpy(p["mean"]), torch.from_numpy(p["var"]),
                torch.from_numpy(p["s"]), torch.from_numpy(p["bb"]),
                training=False, eps=1e-5)).numpy()

        y1 = rt.execute(g, {"x": x})["y"]
        assert _cos(y1, ref(w1)) > 0.9999
        # 同权重重复推理命中缓存
        y1b = rt.execute(g, {"x": x})["y"]
        assert np.allclose(y1, y1b, atol=1e-6)
        # 绑定全新权重数组：缓存失效且输出跟随新权重（零编译）
        g.weights.update(w2)
        y2 = rt.execute(g, {"x": x})["y"]
        assert _cos(y2, ref(w2)) > 0.9999
        assert float(np.abs(y2 - ref(w2)).max()) < 5e-3
        assert float(np.abs(y2 - y1).max()) > 1e-2
        # 原地修改权重后手动清缓存，输出跟随修改
        g.weights["w"][:] *= 0.5
        rt.clear_weight_cache()
        y3 = rt.execute(g, {"x": x})["y"]
        assert _cos(y3, ref(w2)) > 0.9999
        assert float(np.abs(y3 - y2).max()) > 1e-2
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_group_norm_per_group_dynamic_range_and_wide_reduce():
    """GroupNorm 同层跨 group 动态范围极大（VAE 实测 700x 差距）时仍准确。

    覆盖两条近期修复：1) 宽度 2048 (>64) 的分层多行归约；2) NPU 近似 f16 下
    按 group 做 2 的幂缩放，避免大 group 平方溢出、小 group 平方下溢。
    """
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261220)
    shape = (1, 64, 16, 16)
    groups = 8
    cpg = shape[1] // groups
    x = _f32(rng.standard_normal(shape))
    scales = [600.0, 0.05, 300.0, 0.02, 1.0, 800.0, 0.1, 50.0]
    for g, s in enumerate(scales):
        sl = x[:, g * cpg:(g + 1) * cpg]
        sl *= np.float32(s)
        sl += np.float32(rng.standard_normal() * 0.4 * s)
    w = _f32(rng.uniform(0.8, 1.2, shape[1]))
    b = _f32(rng.standard_normal(shape[1]) * 0.1)
    ref = F.group_norm(torch.from_numpy(x), groups, torch.from_numpy(w),
                       torch.from_numpy(b), 1e-6).numpy()

    gb = GraphBuilder("group_norm_dynamic_range")
    gb.add_input("x", shape, "float32")
    gb.add_weight("w", w)
    gb.add_weight("b", b)
    gb.set_shape("y", shape, "float32")
    gb.add_op("GroupNormalization", ["x", "w", "b"], ["y"],
              num_groups=groups, epsilon=1e-6)
    gb.add_output("y", shape, "float32")
    g = gb.build()
    g.weights.update({"w": w, "b": b})

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        y = rt.execute(g, {"x": x})["y"]
        assert y.shape == ref.shape and np.isfinite(y).all()
        assert _cos(y, ref) > 0.9999
        rel = float(np.linalg.norm(y - ref) / (np.linalg.norm(ref) + 1e-6))
        assert rel < 5e-3, rel
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_fused_scale_softmax_and_nd_linear_zero_compile():
    """Z4-14：ND 激活 × 2D 权重合并单次 linear；MatMul->Mul(scalar)->Softmax 融合。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261221)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # 1) 4D 激活 × 2D 权重：应展平所有前导维只发 1 次 linear tile 内核
        x4 = _f32(rng.standard_normal((1, 2, 3, 64)) * 0.25)
        w2 = _f32(rng.standard_normal((64, 64)) * 0.25)
        b2 = _f32(rng.standard_normal(64) * 0.25)
        gb = GraphBuilder("gemm_4d_2d_weight")
        gb.add_input("x", (1, 2, 3, 64), "float32")
        gb.add_input("w", (64, 64), "float32")
        gb.add_input("b", (64,), "float32")
        gb.set_shape("y", (1, 2, 3, 64), "float32")
        gb.add_op("Gemm", ["x", "w", "b"], ["y"])
        gb.add_output("y", (1, 2, 3, 64), "float32")
        y = rt.execute(gb.build(), {"x": x4, "w": w2, "b": b2})["y"]
        ref = (x4.reshape(-1, 64) @ w2 + b2).reshape(1, 2,3, 64)
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 5e-3
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["kernel_calls"] == 1

        # 2) (x @ w) * s -> Softmax 融合：s 为运行期标量端口，width=256/77 均命中
        for tag, a_shape, b_shape, bcast, scale, kind in (
            ("w256", (2, 5, 256), (256, 256), False, 0.125, "softmax_scale_w256"),
            ("w77", (1, 256, 64), (1, 64, 77), False, 0.125, "softmax_scale_w77"),
            ("w77_s03", (1, 256, 64), (1, 64, 77), False, 0.3, "softmax_scale_w77"),
        ):
            a = _f32(rng.standard_normal(a_shape))
            b = _f32(rng.standard_normal(b_shape))
            s = _f32(np.asarray([scale]))
            gb = GraphBuilder(f"fused_scale_sm_{tag}")
            gb.add_input("a", a_shape, "float32")
            gb.add_input("b", b_shape, "float32")
            gb.add_input("s", (1,), "float32")
            out_shape = a_shape[:-1] + (b_shape[-1],)
            gb.set_shape("mm", out_shape, "float32")
            gb.add_op("MatMul", ["a", "b"], ["mm"])
            gb.set_shape("sc", out_shape, "float32")
            gb.add_op("Mul", ["mm", "s"], ["sc"])
            gb.set_shape("y", out_shape, "float32")
            gb.add_op("Softmax", ["sc"], ["y"], axis=-1)
            gb.add_output("y", out_shape, "float32")
            before = rt.stats()["per_kind"].copy()
            y = rt.execute(gb.build(), {"a": a, "b": b, "s": s})["y"]
            mm = np.matmul(a, b) if not bcast else np.matmul(
                a[None], b[None]).reshape(out_shape)
            z = mm * np.float32(scale)
            z = z - z.max(axis=-1, keepdims=True)
            e = np.exp(z)
            ref = e / e.sum(axis=-1, keepdims=True)
            assert y.shape == out_shape
            assert _cos(y, ref) > 0.9999, tag
            assert float(np.abs(y - ref).max()) < 2e-3, tag
            assert float(np.abs(y.sum(axis=-1) - 1.0).max()) < 2e-3, tag
            after = rt.stats()["per_kind"]
            assert after.get(kind, 0) > before.get(kind, 0), tag
            assert rt.stats()["compile_calls"] == 0

        # 3) 未预编译 width=100：不命中融合内核时正确回退（mul + 通用 Softmax）
        a = _f32(rng.standard_normal((2, 5, 100)))
        b = _f32(rng.standard_normal((100, 100)))
        s = _f32(np.asarray([0.2]))
        gb = GraphBuilder("scale_sm_fallback_w100")
        gb.add_input("a", (2, 5, 100), "float32")
        gb.add_input("b", (100, 100), "float32")
        gb.add_input("s", (1,), "float32")
        gb.set_shape("mm", (2, 5, 100), "float32")
        gb.add_op("MatMul", ["a", "b"], ["mm"])
        gb.set_shape("sc", (2, 5, 100), "float32")
        gb.add_op("Mul", ["mm", "s"], ["sc"])
        gb.set_shape("y", (2, 5, 100), "float32")
        gb.add_op("Softmax", ["sc"], ["y"], axis=-1)
        gb.add_output("y", (2, 5, 100), "float32")
        y = rt.execute(gb.build(), {"a": a, "b": b, "s": s})["y"]
        z = np.matmul(a, b) * np.float32(0.2)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        ref = e / e.sum(axis=-1, keepdims=True)
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 2e-3
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_exact_k640_n640_linear_tile_zero_compile():
    """Z4-15：K=N=640 的 linear 命中精确 K=640/N=640 tile，不再补 64 行并拆 3 个 N tile。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261222)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        x = _f32(rng.standard_normal((4, 640)) * 0.1)
        w = _f32(rng.standard_normal((640, 640)) * 0.1)
        b = _f32(rng.standard_normal(640) * 0.1)
        gb = GraphBuilder("gemm_k640_n640")
        gb.add_input("x", (4, 640), "float32")
        gb.add_input("w", (640, 640), "float32")
        gb.add_input("b", (640,), "float32")
        gb.set_shape("y", (4, 640), "float32")
        gb.add_op("Gemm", ["x", "w", "b"], ["y"])
        gb.add_output("y", (4, 640), "float32")
        before = rt.stats()["per_kind"].get("linear_mtile_m256_k640_n640", 0)
        y = rt.execute(gb.build(), {"x": x, "w": w, "b": b})["y"]
        ref = x @ w + b
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 5e-3
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["kernel_calls"] == 1
        assert st["per_kind"].get("linear_mtile_m256_k640_n640", 0) == before + 1
    finally:
        rt.close()


def test_wide_row_softmax_and_layernorm_zero_compile():
    """Z4-16：2560 行整批缩放 Softmax（10 头×256 行）与 256 行 640 宽 LayerNorm 单内核命中。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261223)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # 1) self-attn 形态 (10,256,256) 缩放 Softmax：2560 行内核 1 次调用
        a = _f32(rng.standard_normal((10, 256, 64)) * 0.2)
        b = _f32(rng.standard_normal((64, 256)) * 0.2)
        s = _f32(np.asarray([0.125]))
        gb = GraphBuilder("wide_scale_sm_w256")
        gb.add_input("a", (10, 256, 64), "float32")
        gb.add_input("b", (64, 256), "float32")
        gb.add_input("s", (1,), "float32")
        gb.set_shape("mm", (10, 256, 256), "float32")
        gb.add_op("MatMul", ["a", "b"], ["mm"])
        gb.set_shape("sc", (10, 256, 256), "float32")
        gb.add_op("Mul", ["mm", "s"], ["sc"])
        gb.set_shape("y", (10, 256, 256), "float32")
        gb.add_op("Softmax", ["sc"], ["y"], axis=-1)
        gb.add_output("y", (10, 256, 256), "float32")
        before = rt.stats()["per_kind"].copy()
        y = rt.execute(gb.build(), {"a": a, "b": b, "s": s})["y"]
        mm = np.matmul(a, b) * np.float32(0.125)
        mm = mm - mm.max(axis=-1, keepdims=True)
        e = np.exp(mm)
        ref = e / e.sum(axis=-1, keepdims=True)
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 2e-3
        assert float(np.abs(y.sum(axis=-1) - 1.0).max()) < 2e-3
        after = rt.stats()
        assert after["compile_calls"] == 0
        assert after["per_kind"].get("softmax_scale_w256_r2560", 0) == before.get("softmax_scale_w256_r2560", 0) + 1
        assert after["per_kind"].get("softmax_scale_w256", 0) == before.get("softmax_scale_w256", 0)

        # 2) cross-attn 形态 (10,256,77) 缩放 Softmax：命中 w77 2560 行 padding 内核
        a2 = _f32(rng.standard_normal((10, 256, 64)) * 0.2)
        b2 = _f32(rng.standard_normal((10, 64, 77)) * 0.2)
        gb2 = GraphBuilder("wide_scale_sm_w77")
        gb2.add_input("a", (10, 256, 64), "float32")
        gb2.add_input("b", (10, 64, 77), "float32")
        gb2.add_input("s", (1,), "float32")
        gb2.set_shape("mm", (10, 256, 77), "float32")
        gb2.add_op("MatMul", ["a", "b"], ["mm"])
        gb2.set_shape("sc", (10, 256, 77), "float32")
        gb2.add_op("Mul", ["mm", "s"], ["sc"])
        gb2.set_shape("y", (10, 256, 77), "float32")
        gb2.add_op("Softmax", ["sc"], ["y"], axis=-1)
        gb2.add_output("y", (10, 256, 77), "float32")
        before2 = rt.stats()["per_kind"].copy()
        y2 = rt.execute(gb2.build(), {"a": a2, "b": b2, "s": s})["y"]
        mm2 = np.matmul(a2, b2) * np.float32(0.125)
        mm2 = mm2 - mm2.max(axis=-1, keepdims=True)
        e2 = np.exp(mm2)
        ref2 = e2 / e2.sum(axis=-1, keepdims=True)
        assert _cos(y2, ref2) > 0.9999
        assert float(np.abs(y2 - ref2).max()) < 2e-3
        assert float(np.abs(y2.sum(axis=-1) - 1.0).max()) < 2e-3
        after2 = rt.stats()
        assert after2["compile_calls"] == 0
        assert after2["per_kind"].get("softmax_scale_w77_r2560", 0) == before2.get("softmax_scale_w77_r2560", 0) + 1
        assert after2["per_kind"].get("softmax_scale_w77", 0) == before2.get("softmax_scale_w77", 0)

        # 3) 640 宽 256 行 LayerNorm：走 256 行整批内核 1 次调用
        x = _f32(rng.standard_normal((256, 640)) * 0.5)
        sc = _f32(np.ones(640, np.float32) * 1.1 + rng.standard_normal(640) * 0.05)
        bi = _f32(rng.standard_normal(640) * 0.05)
        gb3 = GraphBuilder("wide_ln_640")
        gb3.add_input("x", (256, 640), "float32")
        gb3.add_input("sc", (640,), "float32")
        gb3.add_input("bi", (640,), "float32")
        gb3.set_shape("y", (256, 640), "float32")
        gb3.add_op("LayerNormalization", ["x", "sc", "bi"], ["y"], axis=-1, epsilon=1e-5)
        gb3.add_output("y", (256, 640), "float32")
        before3 = rt.stats()["per_kind"].copy()
        y3 = rt.execute(gb3.build(), {"x": x, "sc": sc, "bi": bi})["y"]
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
        ref3 = (x - mu) / np.sqrt(var + 1e-5) * sc + bi
        assert _cos(y3, ref3) > 0.9999
        assert float(np.abs(y3 - ref3).max()) < 0.02
        after3 = rt.stats()
        assert after3["compile_calls"] == 0
        assert after3["per_kind"].get("layernorm_w640_r256", 0) == before3.get("layernorm_w640_r256", 0) + 1
        assert after3["per_kind"].get("layernorm_w640", 0) == before3.get("layernorm_w640", 0)
    finally:
        rt.close()


def test_kernel_output_views_do_not_alias_prior_results():
    """Z4-17：copy=False 输出视图由调用点及时拷贝，同 kind 后续调用不覆盖先前结果。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261224)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        x1 = _f32(rng.standard_normal((1, 64)))
        x2 = _f32(rng.standard_normal((1, 64)))
        sc = _f32(np.ones(64, np.float32))
        bi = _f32(np.zeros(64, np.float32))
        # 同一图连续两次 64 宽单行 LayerNorm（直返路径）
        gb = GraphBuilder("ln_no_alias")
        gb.add_input("x1", (1, 64), "float32")
        gb.add_input("x2", (1, 64), "float32")
        gb.add_input("sc", (64,), "float32")
        gb.add_input("bi", (64,), "float32")
        gb.set_shape("y1", (1, 64), "float32")
        gb.add_op("LayerNormalization", ["x1", "sc", "bi"], ["y1"], axis=-1, epsilon=1e-5)
        gb.set_shape("y2", (1, 64), "float32")
        gb.add_op("LayerNormalization", ["x2", "sc", "bi"], ["y2"], axis=-1, epsilon=1e-5)
        gb.add_output("y1", (1, 64), "float32")
        gb.add_output("y2", (1, 64), "float32")
        out = rt.execute(gb.build(), {"x1": x1, "x2": x2, "sc": sc, "bi": bi})
        for name, xx in (("y1", x1), ("y2", x2)):
            ref = (xx - xx.mean(-1, keepdims=True)) / np.sqrt(xx.var(-1, keepdims=True) + 1e-5)
            assert _cos(out[name], ref) > 0.9999
            assert float(np.abs(out[name] - ref).max()) < 0.02
        # 同一图连续两次单行 64 宽 Softmax（直返路径）
        a1 = _f32(rng.standard_normal((1, 64)) * 0.5)
        a2 = _f32(rng.standard_normal((1, 64)) * 0.5)
        gb2 = GraphBuilder("sm_no_alias")
        gb2.add_input("a1", (1, 64), "float32")
        gb2.add_input("a2", (1, 64), "float32")
        gb2.set_shape("s1", (1, 64), "float32")
        gb2.add_op("Softmax", ["a1"], ["s1"], axis=-1)
        gb2.set_shape("s2", (1, 64), "float32")
        gb2.add_op("Softmax", ["a2"], ["s2"], axis=-1)
        gb2.add_output("s1", (1, 64), "float32")
        gb2.add_output("s2", (1, 64), "float32")
        out2 = rt.execute(gb2.build(), {"a1": a1, "a2": a2})
        for name, xx in (("s1", a1), ("s2", a2)):
            e = np.exp(xx - xx.max())
            ref = e / e.sum()
            assert _cos(out2[name], ref) > 0.9999
            assert float(np.abs(out2[name] - ref).max()) < 2e-3
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_exact_n320_conv_linear_tiles_zero_compile():
    """Z4-18：SDXL 卷积 im2col 的 N=320 输出命中精确 K=960/N=320 与 K=256/N=320 tile。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261225)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        x = _f32(rng.standard_normal((256, 2880)) * 0.1)
        w = _f32(rng.standard_normal((2880, 320)) * 0.05)
        b = _f32(rng.standard_normal(320) * 0.1)
        gb = GraphBuilder("conv_im2col_k2880_n320")
        gb.add_input("x", (256, 2880), "float32")
        gb.add_input("w", (2880, 320), "float32")
        gb.add_input("b", (320,), "float32")
        gb.set_shape("y", (256, 320), "float32")
        gb.add_op("Gemm", ["x", "w", "b"], ["y"])
        gb.add_output("y", (256, 320), "float32")
        before = rt.stats()["per_kind"].copy()
        y = rt.execute(gb.build(), {"x": x, "w": w, "b": b})["y"]
        ref = x @ w + b
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 2e-2
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get("linear_mtile_m256_k960_n320", 0) == before.get("linear_mtile_m256_k960_n320", 0) + 3
        assert st["per_kind"].get("linear_mtile_m256_k1024_n256", 0) == before.get("linear_mtile_m256_k1024_n256", 0)

        # 小输入 1×1 卷积（K=36/N=320）命中 K=256/N=320 单内核
        x2 = _f32(rng.standard_normal((256, 36)) * 0.1)
        w2 = _f32(rng.standard_normal((36, 320)) * 0.05)
        gb2 = GraphBuilder("conv_im2col_k36_n320")
        gb2.add_input("x", (256, 36), "float32")
        gb2.add_input("w", (36, 320), "float32")
        gb2.add_input("b", (320,), "float32")
        gb2.set_shape("y", (256, 320), "float32")
        gb2.add_op("Gemm", ["x", "w", "b"], ["y"])
        gb2.add_output("y", (256, 320), "float32")
        before2 = rt.stats()["per_kind"].copy()
        y2 = rt.execute(gb2.build(), {"x": x2, "w": w2, "b": b})["y"]
        ref2 = x2 @ w2 + b
        assert _cos(y2, ref2) > 0.9999
        assert float(np.abs(y2 - ref2).max()) < 2e-2
        st2 = rt.stats()
        assert st2["compile_calls"] == 0
        assert st2["per_kind"].get("linear_mtile_m256_k256_n320", 0) == before2.get("linear_mtile_m256_k256_n320", 0) + 1
    finally:
        rt.close()


def test_vae_decoder_linear_tiles_zero_compile():
    """Z4-19：SDXL VAE Decoder 高频形状命中新增精确 tile，零编译且数值正确。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261227)
    cases = [
        ((256, 4608, 512), "linear_mtile_m256_k640_n640", 8),
        ((64, 4608, 512), "linear_mtile_m64_k2304_n512", 2),
        ((4096, 1152, 128), "linear_mtile_m4096_k1152_n128", 1),
        ((1024, 2304, 256), "linear_mtile_k2304_n256", 1),
        ((4096, 2304, 256), "linear_mtile_m2048_k1152_n256", 4),
        ((1024, 4608, 512), "linear_mtile_k1024_n512", 5),
        ((4096, 1152, 3), "linear_mtile_m4096_k1152_n16", 1),
        ((64, 64, 512), "linear_mtile_m64_k64_n512", 1),
    ]
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for (m, k, n), expected, calls in cases:
            x = _f32(rng.standard_normal((m, k)) * 0.05)
            w = _f32(rng.standard_normal((k, n)) * 0.05)
            b = _f32(rng.standard_normal(n) * 0.1)
            gb = GraphBuilder(f"vae_linear_{m}_{k}_{n}")
            gb.add_input("x", (m, k), "float32")
            gb.add_input("w", (k, n), "float32")
            gb.add_input("b", (n,), "float32")
            gb.set_shape("y", (m, n), "float32")
            gb.add_op("Gemm", ["x", "w", "b"], ["y"])
            gb.add_output("y", (m, n), "float32")
            before = rt.stats()["per_kind"].get(expected, 0)
            y = rt.execute(gb.build(), {"x": x, "w": w, "b": b})["y"]
            ref = x @ w + b
            assert _cos(y, ref) > 0.9999, (m, k, n)
            assert float(np.abs(y - ref).max()) < 2e-2, (m, k, n)
            st = rt.stats()
            assert st["compile_calls"] == 0
            assert st["per_kind"].get(expected, 0) == before + calls, (m, k, n, expected)
    finally:
        rt.close()


def test_nhwc_im2col_weight_reorder_cache_zero_compile():
    """Z4-20：NHWC 顺序 im2col + 权重重排热缓存；重复命中、换权重重建、原地改清缓存。"""
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261228)
    xs = (1, 16, 16, 16)
    x = _f32(rng.standard_normal(xs) * 0.4)
    ws = (32, 16, 3, 3)
    w1 = _f32(rng.standard_normal(ws) * 0.2)
    w2 = _f32(rng.standard_normal(ws) * 0.2)
    b = _f32(rng.standard_normal(32) * 0.05)
    attrs = dict(strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1],
                 group=1, kernel_shape=[3, 3], auto_pad="NOTSET")
    gb = GraphBuilder("nhwc_im2col_conv")
    gb.add_input("x", xs, "float32")
    gb.add_weight("w", w1)
    gb.add_weight("b", b)
    out_shape = (1, 32, 16, 16)
    gb.set_shape("y", out_shape, "float32")
    gb.add_op("Conv", ["x", "w", "b"], ["y"], **attrs)
    gb.add_output("y", out_shape, "float32")
    g = gb.build()
    g.weights.update({"w": w1, "b": b})

    def ref(w):
        return F.conv2d(torch.from_numpy(x), torch.from_numpy(w),
                        torch.from_numpy(b), padding=1).numpy()

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        y1 = rt.execute(g, {"x": x})["y"]
        assert _cos(y1, ref(w1)) > 0.9999
        assert float(np.abs(y1 - ref(w1)).max()) < 1e-2
        cache = rt._conv_weight_cache
        assert len(cache) == 1
        wk1 = next(iter(cache.values()))[1]
        # 同权重重复推理命中缓存（不再整权重重排）
        y1b = rt.execute(g, {"x": x})["y"]
        assert len(cache) == 1 and next(iter(cache.values()))[1] is wk1
        assert np.allclose(y1, y1b, atol=1e-6)
        # 换新权重数组：缓存重建、输出跟随新权重，仍零编译
        g.weights["w"] = w2
        y2 = rt.execute(g, {"x": x})["y"]
        assert _cos(y2, ref(w2)) > 0.9999
        assert float(np.abs(y2 - ref(w2)).max()) < 1e-2
        assert float(np.abs(y2 - y1).max()) > 1e-2
        ent2 = [v for k, v in cache.items() if v[0]() is w2]
        assert len(ent2) == 1 and ent2[0][1] is not wk1
        # 原地改权重后清缓存：输出跟随修改
        w2[:] *= 0.5
        rt.clear_weight_cache()
        y3 = rt.execute(g, {"x": x})["y"]
        assert _cos(y3, ref(w2)) > 0.9999
        assert float(np.abs(y3 - y2).max()) > 1e-2
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_native_conv2d_kernel_dispatch_weight_swap_zero_compile():
    """Z4-26：原生 Conv2D 桶按 x/w/b[/r] 运行期端口执行，换权重不重编且零编译。"""
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261230)
    xs = (1, 4, 32, 32)
    x = _f32(rng.standard_normal(xs) * 0.4)
    ws = (4, 4, 1, 1)
    w1 = _f32(rng.standard_normal(ws) * 0.2)
    w2 = _f32(rng.standard_normal(ws) * 0.2)
    b1 = _f32(rng.standard_normal(4) * 0.05)
    b2 = _f32(rng.standard_normal(4) * 0.05)
    attrs = dict(strides=[1, 1], pads=[0, 0, 0, 0], dilations=[1, 1],
                 group=1, kernel_shape=[1, 1], auto_pad="NOTSET")
    gb = GraphBuilder("native_conv2d_weight_swap")
    gb.add_input("x", xs, "float32")
    gb.add_weight("w", w1)
    gb.add_weight("b", b1)
    gb.set_shape("y", xs, "float32")
    gb.add_op("Conv", ["x", "w", "b"], ["y"], **attrs)
    gb.add_output("y", xs, "float32")
    g = gb.build()
    g.weights.update({"w": w1, "b": b1})
    kind = "conv2d_n1_c4_h32_w32_o4_k1x1_s1x1_p0"

    def ref(w, b):
        return F.conv2d(torch.from_numpy(x), torch.from_numpy(w),
                        torch.from_numpy(b)).numpy()

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        y1 = rt.execute(g, {"x": x})["y"]
        assert _cos(y1, ref(w1, b1)) > 0.9999
        assert float(np.abs(y1 - ref(w1, b1)).max()) < 5e-3
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get(kind) == 1
        g.weights.update({"w": w2, "b": b2})
        y2 = rt.execute(g, {"x": x})["y"]
        assert _cos(y2, ref(w2, b2)) > 0.9999
        assert float(np.abs(y2 - y1).max()) > 1e-2
        assert rt.stats()["compile_calls"] == 0
        assert rt.stats()["per_kind"].get(kind) == 2

        # 带残差 Add 融合的原生 Conv2D 桶（内核内完成 Conv+bias+residual）。
        xr = _f32(rng.standard_normal((1, 128, 128, 128)) * 0.2)
        wr = _f32(rng.standard_normal((256, 128, 1, 1)) * 0.08)
        br = _f32(rng.standard_normal(256) * 0.05)
        rr = _f32(rng.standard_normal((1, 256, 128, 128)) * 0.3)
        gbr = GraphBuilder("native_conv2d_residual")
        gbr.add_input("x", xr.shape, "float32")
        gbr.add_input("r", rr.shape, "float32")
        gbr.add_weight("w", wr)
        gbr.add_weight("b", br)
        gbr.set_shape("c", rr.shape, "float32")
        gbr.add_op("Conv", ["x", "w", "b"], ["c"], strides=[1, 1],
                   pads=[0, 0, 0, 0], dilations=[1, 1], group=1,
                   kernel_shape=[1, 1], auto_pad="NOTSET")
        gbr.set_shape("y", rr.shape, "float32")
        gbr.add_op("Add", ["r", "c"], ["y"])
        gbr.add_output("y", rr.shape, "float32")
        gr = gbr.build()
        gr.weights.update({"w": wr, "b": br})
        add_before = rt.stats()["per_kind"].get("add", 0)
        yr = rt.execute(gr, {"x": xr, "r": rr})["y"]
        refr = F.conv2d(torch.from_numpy(xr), torch.from_numpy(wr),
                        torch.from_numpy(br)).numpy() + rr
        assert _cos(yr, refr) > 0.999
        assert float(np.abs(yr - refr).max()) < 0.05
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get("add", 0) == add_before
        assert st["per_kind"].get(
            "conv2d_n1_c128_h128_w128_o256_k1x1_s1x1_p0_res") == 1
    finally:
        rt.close()


def test_fused_gn_silu_conv2d_dispatch_weight_swap_zero_compile():
    """Z4-28：GN+SiLU+Conv[+residual] 融合桶运行期端口换权重零重编。"""
    import torch
    import torch.nn.functional as F
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261231)
    xs = (1, 512, 32, 32)
    x = _f32(rng.standard_normal(xs) * 0.3)
    scale = _f32(rng.uniform(0.5, 1.5, (512,)))
    bias = _f32(rng.uniform(-0.2, 0.2, (512,)))
    ws = (8, 512, 3, 3)
    w1 = _f32(rng.standard_normal(ws) * 0.02)
    w2 = _f32(rng.standard_normal(ws) * 0.02)
    cb1 = _f32(rng.standard_normal(8) * 0.02)
    cb2 = _f32(rng.standard_normal(8) * 0.02)

    gb = GraphBuilder("fused_gn_silu_conv_weight_swap")
    gb.add_input("x", xs, "float32")
    gb.add_input("scale", (512,), "float32")
    gb.add_input("bias", (512,), "float32")
    gb.add_weight("w", w1)
    gb.add_weight("cb", cb1)
    gb.set_shape("g", xs, "float32")
    gb.add_op("GroupNormalization", ["x", "scale", "bias"], ["g"],
              num_groups=32, epsilon=1e-6)
    gb.set_shape("sig", xs, "float32")
    gb.add_op("Sigmoid", ["g"], ["sig"])
    gb.set_shape("silu", xs, "float32")
    gb.add_op("Mul", ["g", "sig"], ["silu"])
    gb.set_shape("y", (1, 8, 32, 32), "float32")
    gb.add_op("Conv", ["silu", "w", "cb"], ["y"],
              strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1],
              group=1, kernel_shape=[3, 3], auto_pad="NOTSET")
    gb.add_output("y", (1, 8, 32, 32), "float32")
    g = gb.build()
    g.weights.update({"w": w1, "cb": cb1})
    kind = "gn_silu_conv2d_n1_c512_h32_w32_o8_g32_e1em06_k3x3_s1x1_p1"
    gn_ref = F.silu(F.group_norm(
        torch.from_numpy(x), 32, torch.from_numpy(scale), torch.from_numpy(bias), 1e-6
    )).numpy()

    def ref(w, cb):
        return F.conv2d(torch.from_numpy(gn_ref), torch.from_numpy(w),
                        torch.from_numpy(cb), stride=1, padding=1).numpy()

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        y1 = rt.execute(g, {"x": x, "scale": scale, "bias": bias})["y"]
        assert _cos(y1, ref(w1, cb1)) > 0.9999
        assert float(np.abs(y1 - ref(w1, cb1)).max()) < 5e-3
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get(kind) == 1
        assert st["per_kind"].get("groupnorm_silu_n1_c512_h32_w32_g32_e1em06", 0) == 0
        assert st["per_kind"].get("conv2d_n1_c512_h32_w32_o8_k3x3_s1x1_p1", 0) == 0
        g.weights.update({"w": w2, "cb": cb2})
        y2 = rt.execute(g, {"x": x, "scale": scale, "bias": bias})["y"]
        assert _cos(y2, ref(w2, cb2)) > 0.9999
        assert float(np.abs(y2 - y1).max()) > 1e-2
        assert rt.stats()["compile_calls"] == 0
        assert rt.stats()["per_kind"].get(kind) == 2

        # residual 变体：GN+SiLU+Conv+Add 单内核完成，不额外发射 add
        wr = _f32(rng.standard_normal((512, 512, 3, 3)) * 0.02)
        cr = _f32(rng.standard_normal(512) * 0.02)
        rr = _f32(rng.standard_normal(xs) * 0.3)
        gbr = GraphBuilder("fused_gn_silu_conv_residual")
        gbr.add_input("x", xs, "float32")
        gbr.add_input("scale", (512,), "float32")
        gbr.add_input("bias", (512,), "float32")
        gbr.add_input("r", xs, "float32")
        gbr.add_weight("w", wr)
        gbr.add_weight("cb", cr)
        gbr.set_shape("g", xs, "float32")
        gbr.add_op("GroupNormalization", ["x", "scale", "bias"], ["g"],
                   num_groups=32, epsilon=1e-6)
        gbr.set_shape("sig", xs, "float32")
        gbr.add_op("Sigmoid", ["g"], ["sig"])
        gbr.set_shape("silu", xs, "float32")
        gbr.add_op("Mul", ["g", "sig"], ["silu"])
        gbr.set_shape("c", xs, "float32")
        gbr.add_op("Conv", ["silu", "w", "cb"], ["c"],
                   strides=[1, 1], pads=[1, 1, 1, 1], dilations=[1, 1],
                   group=1, kernel_shape=[3, 3], auto_pad="NOTSET")
        gbr.set_shape("y", xs, "float32")
        gbr.add_op("Add", ["r", "c"], ["y"])
        gbr.add_output("y", xs, "float32")
        gr = gbr.build()
        gr.weights.update({"w": wr, "cb": cr})
        add_before = rt.stats()["per_kind"].get("add", 0)
        yr = rt.execute(gr, {"x": x, "scale": scale, "bias": bias, "r": rr})["y"]
        refr = F.conv2d(torch.from_numpy(gn_ref), torch.from_numpy(wr),
                        torch.from_numpy(cr), stride=1, padding=1).numpy() + rr
        assert _cos(yr, refr) > 0.999
        assert float(np.abs(yr - refr).max()) < 0.05
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get("add", 0) == add_before
        assert st["per_kind"].get(
            "gn_silu_conv2d_n1_c512_h32_w32_o512_g32_e1em06_k3x3_s1x1_p1_res") == 1
    finally:
        rt.close()


def test_softmax_scale_w1024_kernel_zero_compile():
    """Z4-28：1024 token×1024 宽度缩放 Softmax 命中 256 行 tile 内核（4 次调用）。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261232)
    x = _f32(rng.standard_normal((1024, 1024)) * 2.0)
    sc = 0.04419417
    xr = x.astype(np.float64) * sc
    xr -= xr.max(axis=1, keepdims=True)
    ex = np.exp(xr)
    ref = _f32(ex / ex.sum(axis=1, keepdims=True))
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        y = rt._softmax(x, axis=-1, scale=sc)
        assert _cos(y, ref) > 0.99999
        assert float(np.abs(y - ref).max()) < 1e-4
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get("softmax_scale_w1024") == 4
    finally:
        rt.close()


def test_softmax_scale_w4096_kernel_zero_compile():
    """Z4-29：VAE tile64 mid-attention 宽度 4096 缩放 Softmax 命中专用内核。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261233)
    x = _f32(rng.standard_normal((256, 4096)) * 2.0)
    sc = 0.04419417
    xr = x.astype(np.float64) * sc
    xr -= xr.max(axis=1, keepdims=True)
    ex = np.exp(xr)
    ref = _f32(ex / ex.sum(axis=1, keepdims=True))
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        y = rt._softmax(x, axis=-1, scale=sc)
        assert _cos(y, ref) > 0.99999
        assert float(np.abs(y - ref).max()) < 1e-4
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get("softmax_scale_w4096") == 1
    finally:
        rt.close()


def test_z9_wide_softmax_host_fast_path_zero_compile():
    """Z9-1：未命中固定宽度内核的任意宽度走 host f32 原地 softmax，零编译且精确。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261291)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for shape, axis, sc in (
            ((2, 3, 130), -1, None),
            ((4, 100), -1, 0.125),
            ((2, 3, 130), 1, 0.125),
            ((2, 2040), -1, 0.125),   # 宽张量（未命中 w2040 精确内核）
        ):
            x = _f32(rng.standard_normal(shape) * 2.5)
            y = rt._softmax(x, axis=axis, scale=sc)
            xr = x.astype(np.float64)
            if sc is not None:
                xr = xr * float(sc)
            xr -= xr.max(axis=axis, keepdims=True)
            ex = np.exp(xr)
            ref = _f32(ex / ex.sum(axis=axis, keepdims=True))
            assert y.shape == shape
            assert _cos(y, ref) > 0.999999, (shape, axis, sc)
            assert float(np.abs(y - ref).max()) < 1e-5, (shape, axis, sc)
            assert float(np.abs(y.sum(axis=axis) - 1.0).max()) < 1e-5, (shape, axis, sc)
        st = rt.stats()
        assert st["compile_calls"] == 0
        # Z9-1 路径不再依赖多趟 NPU softmax 逐元素/归约内核
        assert st["kernel_calls"] == 0
    finally:
        rt.close()


def test_vae_decoder_adaptive_tile_plan():
    """Z4-29：自适应 decoder 分块——对齐 64 的尺寸用 512px tile，1080p 用 256px。"""
    import importlib.util
    from pathlib import Path

    p = (Path(__file__).resolve().parents[1] / "comfy_plugin"
         / "ComfyUI-NPUX" / "npux_npu_vae.py")
    spec = importlib.util.spec_from_file_location("npux_npu_vae_z429", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.choose_decoder_tile(135, 240) == 32   # 1080×1920
    # Z4-36 口径修正：attention 改为未归一化 exp@V 后，单 tile96 实测约 14.8s，
    # 略高于 16×tile32（约 12.8s），因此 96×96 自动选择回落到 32。
    assert mod.choose_decoder_tile(96, 96) == 32
    assert mod.choose_decoder_tile(48, 48) == 32     # 太小不选大 tile
    assert mod.choose_decoder_tile(64, 64) == 64     # 512×512：1 tile vs 9
    assert mod.choose_decoder_tile(64, 96) == 64     # 512×768：2 tiles vs 12
    # Z4-33：512/768/1024 正方形整图均可直接命中各自原生整图桶（不走分块）。
    assert mod.NpuVaeRuntime._decode_plan(64, 64) == (True, 64, 0)
    assert mod.NpuVaeRuntime._decode_plan(96, 96) == (True, 96, 0)
    assert mod.NpuVaeRuntime._decode_plan(128, 128) == (True, 128, 0)
    assert mod.NpuVaeRuntime._decode_plan(20, 20) == (True, 20, 0)
    # Z4-34：任意 H×W 均整图直连（非规则 1080p/900×900 走通用空间分块链）
    assert mod.NpuVaeRuntime._native_direct_shape(135, 240) is True
    # 用户显式 tile 只接受 512/768/1024px（latent 64/96/128）及兼容档 32。
    assert mod.validate_decoder_tile(64) == 64
    assert mod.validate_decoder_tile(96) == 96
    assert mod.validate_decoder_tile(128) == 128
    try:
        mod.validate_decoder_tile(80)
    except ValueError as e:
        assert "640px" in str(e)
    else:
        raise AssertionError("不支持的 tile 应直接报错，不能偷偷改成其它 tile")


def test_vae_encoder_arbitrary_shape_plan():
    """Z21-1：VAE 编码解除 8 倍数硬限制——任意 H/W（>=8）都按真实尺寸整图动态直连，
    latent 空间为 floor(H/8)×floor(W/8)，不再走带 GroupNorm 偏差的像素分块路径。"""
    import importlib.util
    from pathlib import Path

    p = (Path(__file__).resolve().parents[1] / "comfy_plugin"
         / "ComfyUI-NPUX" / "npux_npu_vae.py")
    spec = importlib.util.spec_from_file_location("npux_npu_vae_z21", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    plan = mod.NpuVaeRuntime.encode_plan
    assert plan(900, 900) == (900, 900, 112, 112)
    assert plan(675, 900) == (675, 900, 84, 112)
    assert plan(64, 96) == (64, 96, 8, 12)
    assert plan(8, 8) == (8, 8, 1, 1)
    assert plan(320, 128) == (320, 128, 40, 16)
    assert plan(256, 320) == (256, 320, 32, 40)
    assert plan(512, 512) == (512, 512, 64, 64)
    assert plan(1024, 1024) == (1024, 1024, 128, 128)
    assert plan(512, 256) == (512, 256, 64, 32)
    assert plan(1920, 1080) == (1920, 1080, 240, 135)
    try:
        plan(7, 64)
    except ValueError as e:
        assert "8×8" in str(e)
    else:
        raise AssertionError("小于 8px 的尺寸应直接报错")


def test_linear_transposed_weight_cache_zero_compile():
    """Z4-21：Gemm transB 的 F 连续转置权重视图按底层数组缓存 C 连续副本。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261229)
    m, k, n = 64, 96, 32
    x = _f32(rng.standard_normal((m, k)) * 0.2)
    w1_base = _f32(rng.standard_normal((n, k)) * 0.2)
    w2_base = _f32(rng.standard_normal((n, k)) * 0.2)
    b = _f32(rng.standard_normal(n) * 0.05)

    gb = GraphBuilder("linear_transB_weight_cache")
    gb.add_input("x", (m, k), "float32")
    gb.add_weight("w", w1_base)
    gb.add_weight("b", b)
    gb.set_shape("y", (m, n), "float32")
    gb.add_op("Gemm", ["x", "w", "b"], ["y"], transB=1)
    gb.add_output("y", (m, n), "float32")
    g = gb.build()
    g.weights.update({"w": w1_base, "b": b})

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        y1 = rt.execute(g, {"x": x})["y"]
        ref1 = x @ w1_base.T + b
        assert _cos(y1, ref1) > 0.9999
        assert float(np.abs(y1 - ref1).max()) < 2e-2
        cache = rt._linear_weight_cache
        assert len(cache) == 1
        wc1 = next(iter(cache.values()))[1]
        assert wc1.flags["C_CONTIGUOUS"] and wc1.shape == (k, n)
        assert np.array_equal(wc1, w1_base.T)
        # 每次执行 swapaxes 生成新的转置视图对象，仍命中同一份 C 连续缓存
        y1b = rt.execute(g, {"x": x})["y"]
        assert len(cache) == 1
        assert next(iter(cache.values()))[1] is wc1
        assert np.allclose(y1, y1b, atol=1e-6)
        # 换权重：建立新副本、输出跟随新权重，零编译
        g.weights["w"] = w2_base
        y2 = rt.execute(g, {"x": x})["y"]
        ref2 = x @ w2_base.T + b
        assert _cos(y2, ref2) > 0.9999
        assert float(np.abs(y2 - y1).max()) > 1e-3
        wcs = [v[1] for v in cache.values()]
        assert any(wc is not wc1 and np.array_equal(wc, w2_base.T) for wc in wcs)
        # 原地改权重后清缓存：输出跟随修改
        w2_base[:] *= 0.5
        rt.clear_weight_cache()
        assert len(cache) == 0
        y3 = rt.execute(g, {"x": x})["y"]
        ref3 = x @ w2_base.T + b
        assert _cos(y3, ref3) > 0.9999
        assert float(np.abs(y3 - ref3).max()) < 2e-2
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_clip_linear_bmm_tiles_zero_compile():
    """Z4-22：CLIP-L 的 M=128 线性 tile 与 12×77 注意力 bmm 档位零编译命中。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261230)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for k, n, expected in (
                (768, 768, "linear_mtile_m128_k768_n768"),
                (768, 3072, "linear_mtile_m128_k768_n3072"),
                (3072, 768, "linear_mtile_m128_k3072_n768")):
            x = _f32(rng.standard_normal((77, k)) * 0.05)
            w = _f32(rng.standard_normal((k, n)) * 0.05)
            b = _f32(rng.standard_normal(n) * 0.05)
            gb = GraphBuilder(f"clip_linear_{k}_{n}")
            gb.add_input("x", (77, k), "float32")
            gb.add_input("w", (k, n), "float32")
            gb.add_input("b", (n,), "float32")
            gb.set_shape("y", (77, n), "float32")
            gb.add_op("Gemm", ["x", "w", "b"], ["y"])
            gb.add_output("y", (77, n), "float32")
            before = rt.stats()["per_kind"].get(expected, 0)
            y = rt.execute(gb.build(), {"x": x, "w": w, "b": b})["y"]
            ref = x @ w + b
            assert _cos(y, ref) > 0.9999, (k, n)
            assert float(np.abs(y - ref).max()) < 2e-2, (k, n)
            st = rt.stats()
            assert st["compile_calls"] == 0
            assert st["per_kind"].get(expected, 0) == before + 1, (k, n, expected)

        # 12 头 × 77 序列注意力：QK^T 命中 k64/n80，Attn·V 命中 k80/n64
        q = _f32(rng.standard_normal((12, 77, 64)) * 0.1)
        kt = _f32(rng.standard_normal((12, 64, 77)) * 0.1)
        gb = GraphBuilder("clip_bmm_qk")
        gb.add_input("q", (12, 77, 64), "float32")
        gb.add_input("kt", (12, 64, 77), "float32")
        gb.set_shape("y", (12, 77, 77), "float32")
        gb.add_op("MatMul", ["q", "kt"], ["y"])
        gb.add_output("y", (12, 77, 77), "float32")
        before = rt.stats()["per_kind"].get("bmm_12x96_k64_n80", 0)
        y = rt.execute(gb.build(), {"q": q, "kt": kt})["y"]
        ref = np.matmul(q, kt)
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 2e-2
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get("bmm_12x96_k64_n80", 0) == before + 1

        a = _f32(rng.standard_normal((12, 77, 77)) * 0.1)
        v = _f32(rng.standard_normal((12, 77, 64)) * 0.1)
        gb2 = GraphBuilder("clip_bmm_av")
        gb2.add_input("a", (12, 77, 77), "float32")
        gb2.add_input("v", (12, 77, 64), "float32")
        gb2.set_shape("y", (12, 77, 64), "float32")
        gb2.add_op("MatMul", ["a", "v"], ["y"])
        gb2.add_output("y", (12, 77, 64), "float32")
        before2 = rt.stats()["per_kind"].get("bmm_12x96_k80_n64", 0)
        y2 = rt.execute(gb2.build(), {"a": a, "v": v})["y"]
        ref2 = np.matmul(a, v)
        assert _cos(y2, ref2) > 0.9999
        assert float(np.abs(y2 - ref2).max()) < 2e-2
        st2 = rt.stats()
        assert st2["compile_calls"] == 0
        assert st2["per_kind"].get("bmm_12x96_k80_n64", 0) == before2 + 1
    finally:
        rt.close()


def test_z9_bmm_tiled_matmul_matches_ref_zero_compile():
    """Z9-2：固定 bmm tile 内核按通用 M/N 分块填充复用，覆盖 batch 填充与尾部裁剪。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261292)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for B, M, K, N in ((10, 300, 64, 700), (3, 300, 64, 700)):
            q = _f32(rng.standard_normal((B, M, K)) * 0.5)
            kt = _f32(rng.standard_normal((B, K, N)) * 0.5)
            y = rt._matmul(q, kt)
            ref = np.matmul(q.astype(np.float64), kt.astype(np.float64)).astype(np.float32)
            assert y.shape == (B, M, N)
            assert _cos(y, ref) > 0.9999, (B, M, N)
            assert float(np.abs(y - ref).max()) < 5e-2, (B, M, N)
        st = rt.stats()
        assert st["compile_calls"] == 0
        # 两次 (M300,N700) 均命中 bmm tile 分块路径（每个矩阵乘至少 6 个 tile）。
        bmm_kinds = [k for k in st["per_kind"] if k.startswith("bmm_")]
        assert bmm_kinds, st
        assert sum(st["per_kind"][k] for k in bmm_kinds) >= 12, st
        assert all(k.startswith("bmm_") for k in st["per_kind"]), st
    finally:
        rt.close()


def test_z9_decomposed_softmax_pattern_fused_zero_compile():
    """Z9-1b：算后除展开链与前置缩放 Mul 在运行期融合为 host f32 算后除 + PV/div。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileBackend

    rng = np.random.default_rng(20261293)
    q = _f32(rng.standard_normal((1, 4, 64)) * 0.5)
    kt = _f32(rng.standard_normal((1, 64, 600)) * 0.5)
    sc = _f32(np.array([0.125], np.float32))
    v = _f32(rng.standard_normal((600, 64)) * 0.2)
    gb = GraphBuilder("z9_decomposed_softmax")
    gb.add_input("q", (1, 4, 64), "float32")
    gb.add_input("kt", (1, 64, 600), "float32")
    gb.add_input("sc", (1,), "float32")
    gb.add_weight("v", v)
    gb.set_shape("s", (1, 4, 600), "float32")
    gb.add_op("MatMul", ["q", "kt"], ["s"])
    gb.set_shape("s2", (1, 4, 600), "float32")
    gb.add_op("Mul", ["s", "sc"], ["s2"])
    gb.set_shape("p", (1, 4, 600), "float32")
    gb.add_op("Softmax", ["s2"], ["p"], axis=-1)
    gb.set_shape("y", (1, 4, 64), "float32")
    gb.add_op("MatMul", ["p", "v"], ["y"])
    gb.add_output("y", (1, 4, 64), "float32")
    g = gb.build()
    g.weights["v"] = v
    s64 = (q.astype(np.float64) @ kt.astype(np.float64)) * 0.125
    e = np.exp(s64 - s64.max(-1, keepdims=True))
    ref = ((e / e.sum(-1, keepdims=True)) @ v.astype(np.float64)).astype(np.float32)

    backend = ZeroCompileBackend(kernel_dir=KDIR)
    try:
        cg = backend.compile(g)
        assert cg.softmax_div["rewritten"] == 1
        for _ in range(2):
            out = cg.run({"q": q, "kt": kt, "sc": sc})["y"]
            assert _cos(out, ref) > 0.99999
            assert float(np.abs(out - ref).max()) < 5e-3
        st = backend.stats()
        assert st["compile_calls"] == 0
        # 整条 ReduceMax/Sub/Exp/ReduceSum/MatMul/Div + 缩放 Mul 融合后只剩
        # 两个矩阵乘的 linear/bmm 内核调用，没有 reduce/exp/div/softmax 内核。
        assert st["per_kind"]
        assert all(k.startswith("linear_") or k.startswith("bmm_")
                   for k in st["per_kind"]), st
    finally:
        backend.close()


def test_quick_gelu_fusion_zero_compile():
    """Z4-22：Mul(scalar)->Sigmoid->Mul(x,sig) 图融合为 quick_gelu，标量走运行期端口。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261231)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for scale_val in (1.702, 1.5):
            raw = _f32(rng.standard_normal((1, 128)) * 0.8)
            sc = _f32(np.array([scale_val], np.float32))
            gb = GraphBuilder("quick_gelu_fused")
            gb.add_input("raw", (1, 128), "float32")
            gb.add_input("sc", (1,), "float32")
            gb.set_shape("x", (1, 128), "float32")
            gb.add_op("Relu", ["raw"], ["x"])
            gb.set_shape("m", (1, 128), "float32")
            gb.add_op("Mul", ["x", "sc"], ["m"])
            gb.set_shape("sg", (1, 128), "float32")
            gb.add_op("Sigmoid", ["m"], ["sg"])
            gb.set_shape("y", (1, 128), "float32")
            gb.add_op("Mul", ["x", "sg"], ["y"])
            gb.add_output("y", (1, 128), "float32")
            before = rt.stats()["per_kind"].copy()
            y = rt.execute(gb.build(), {"raw": raw, "sc": sc})["y"]
            x = np.maximum(raw, 0.0).astype(np.float32)
            ref = (x * (1.0 / (1.0 + np.exp(-scale_val * x)))).astype(np.float32)
            assert _cos(y, ref) > 0.9999
            assert float(np.abs(y - ref).max()) < 2e-3
            st = rt.stats()
            assert st["compile_calls"] == 0
            assert st["per_kind"].get("quick_gelu", 0) == before.get("quick_gelu", 0) + 1
            assert st["per_kind"].get("sigmoid", 0) == before.get("sigmoid", 0)
        # 输入非 65536 整数倍时按块循环，余数块亦正确
        raw = _f32(rng.standard_normal((1, 70000)) * 0.5)
        sc = _f32(np.array([1.702], np.float32))
        gb = GraphBuilder("quick_gelu_chunk")
        gb.add_input("raw", (1, 70000), "float32")
        gb.add_input("sc", (1,), "float32")
        gb.set_shape("x", (1, 70000), "float32")
        gb.add_op("Relu", ["raw"], ["x"])
        gb.set_shape("m", (1, 70000), "float32")
        gb.add_op("Mul", ["x", "sc"], ["m"])
        gb.set_shape("sg", (1, 70000), "float32")
        gb.add_op("Sigmoid", ["m"], ["sg"])
        gb.set_shape("y", (1, 70000), "float32")
        gb.add_op("Mul", ["x", "sg"], ["y"])
        gb.add_output("y", (1, 70000), "float32")
        before = rt.stats()["per_kind"].get("quick_gelu", 0)
        y = rt.execute(gb.build(), {"raw": raw, "sc": sc})["y"]
        x = np.maximum(raw, 0.0).astype(np.float32)
        ref = (x * (1.0 / (1.0 + np.exp(-1.702 * x)))).astype(np.float32)
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 2e-3
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get("quick_gelu", 0) >= before + 2
    finally:
        rt.close()


def test_softmax_scale_mask_fusion_zero_compile():
    """Z4-23：Mul(scale)->Add(mask)->Softmax 图融合，因果 mask 广播且零编译。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261232)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        q = _f32(rng.standard_normal((1, 12, 77, 64)) * 0.5)
        kt = _f32(rng.standard_normal((1, 12, 64, 77)) * 0.5)
        sc = _f32(np.array([0.125], np.float32))
        mask = _f32(np.triu(np.full((1, 1, 77, 77), -1e9, np.float32), k=1))
        gb = GraphBuilder("softmax_scale_mask")
        gb.add_input("q", (1, 12, 77, 64), "float32")
        gb.add_input("kt", (1, 12, 64, 77), "float32")
        gb.add_input("sc", (1,), "float32")
        gb.add_input("mask", (1, 1, 77, 77), "float32")
        gb.set_shape("scores", (1, 12, 77, 77), "float32")
        gb.add_op("MatMul", ["q", "kt"], ["scores"])
        gb.set_shape("m", (1, 12, 77, 77), "float32")
        gb.add_op("Mul", ["scores", "sc"], ["m"])
        gb.set_shape("a", (1, 12, 77, 77), "float32")
        gb.add_op("Add", ["m", "mask"], ["a"])
        gb.set_shape("y", (1, 12, 77, 77), "float32")
        gb.add_op("Softmax", ["a"], ["y"], axis=-1)
        gb.add_output("y", (1, 12, 77, 77), "float32")
        before = rt.stats()["per_kind"].copy()
        y = rt.execute(gb.build(), {"q": q, "kt": kt, "sc": sc, "mask": mask})["y"]
        x = np.matmul(q, kt).astype(np.float32)
        z = x * 0.125 + mask
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        ref = (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 2e-3
        # 因果约束：每个头第 0 行只有第 0 列可见（跨越 256 行 tile 检查）
        assert np.array_equal(np.argmax(y[..., 0, :], axis=-1), np.zeros((1, 12), int))
        st = rt.stats()
        assert st["compile_calls"] == 0
        assert st["per_kind"].get("softmax_scale_mask_w77", 0) == before.get("softmax_scale_mask_w77", 0) + 4
        assert st["per_kind"].get("softmax_scale_w77", 0) == before.get("softmax_scale_w77", 0)
    finally:
        rt.close()


def test_clip_g_linear_bmm_and_wide_mask_softmax_zero_compile():
    """Z4-24：CLIP-G（hidden=1280、20 头）精确线性/bmm tile 与 2560 行宽 mask Softmax。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261233)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for k, n, expected in (
                (1280, 1280, "linear_mtile_m80_k1280_n1280"),
                (1280, 3840, "linear_mtile_m128_k1280_n3840"),
                (1280, 5120, "linear_mtile_m128_k1280_n5120"),
                (5120, 1280, "linear_mtile_m80_k5120_n1280")):
            x = _f32(rng.standard_normal((77, k)) * 0.03)
            w = _f32(rng.standard_normal((k, n)) * 0.03)
            b = _f32(rng.standard_normal(n) * 0.03)
            gb = GraphBuilder(f"clip_g_linear_{k}_{n}")
            gb.add_input("x", (77, k), "float32")
            gb.add_input("w", (k, n), "float32")
            gb.add_input("b", (n,), "float32")
            gb.set_shape("y", (77, n), "float32")
            gb.add_op("Gemm", ["x", "w", "b"], ["y"])
            gb.add_output("y", (77, n), "float32")
            before = rt.stats()["per_kind"].get(expected, 0)
            y = rt.execute(gb.build(), {"x": x, "w": w, "b": b})["y"]
            ref = x @ w + b
            assert _cos(y, ref) > 0.9999, (k, n)
            assert float(np.abs(y - ref).max()) < 2e-2, (k, n)
            st = rt.stats()
            assert st["compile_calls"] == 0
            assert st["per_kind"].get(expected, 0) == before + 1, (k, n, expected)

        # 20 头 × 77 序列注意力 bmm
        q = _f32(rng.standard_normal((20, 77, 64)) * 0.1)
        kt = _f32(rng.standard_normal((20, 64, 77)) * 0.1)
        gb = GraphBuilder("clip_g_bmm_qk")
        gb.add_input("q", (20, 77, 64), "float32")
        gb.add_input("kt", (20, 64, 77), "float32")
        gb.set_shape("y", (20, 77, 77), "float32")
        gb.add_op("MatMul", ["q", "kt"], ["y"])
        gb.add_output("y", (20, 77, 77), "float32")
        before = rt.stats()["per_kind"].get("bmm_20x96_k64_n80", 0)
        y = rt.execute(gb.build(), {"q": q, "kt": kt})["y"]
        ref = np.matmul(q, kt)
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 2e-2
        assert rt.stats()["per_kind"].get("bmm_20x96_k64_n80", 0) == before + 1

        a = _f32(rng.standard_normal((20, 77, 77)) * 0.1)
        v = _f32(rng.standard_normal((20, 77, 64)) * 0.1)
        gb2 = GraphBuilder("clip_g_bmm_av")
        gb2.add_input("a", (20, 77, 77), "float32")
        gb2.add_input("v", (20, 77, 64), "float32")
        gb2.set_shape("y", (20, 77, 64), "float32")
        gb2.add_op("MatMul", ["a", "v"], ["y"])
        gb2.add_output("y", (20, 77, 64), "float32")
        before2 = rt.stats()["per_kind"].get("bmm_20x96_k80_n64", 0)
        y2 = rt.execute(gb2.build(), {"a": a, "v": v})["y"]
        ref2 = np.matmul(a, v)
        assert _cos(y2, ref2) > 0.9999
        assert float(np.abs(y2 - ref2).max()) < 2e-2
        assert rt.stats()["per_kind"].get("bmm_20x96_k80_n64", 0) == before2 + 1

        # 20 头 × 77 = 1540 行：单次命中 2560 行宽 mask Softmax 内核
        q4 = _f32(rng.standard_normal((1, 20, 77, 64)) * 0.4)
        k4 = _f32(rng.standard_normal((1, 20, 64, 77)) * 0.4)
        sc = _f32(np.array([0.125], np.float32))
        mask = _f32(np.triu(np.full((1, 1, 77, 77), -1e9, np.float32), k=1))
        gb3 = GraphBuilder("clip_g_softmax_wide")
        gb3.add_input("q", (1, 20, 77, 64), "float32")
        gb3.add_input("kt", (1, 20, 64, 77), "float32")
        gb3.add_input("sc", (1,), "float32")
        gb3.add_input("mask", (1, 1, 77, 77), "float32")
        gb3.set_shape("scores", (1, 20, 77, 77), "float32")
        gb3.add_op("MatMul", ["q", "kt"], ["scores"])
        gb3.set_shape("m", (1, 20, 77, 77), "float32")
        gb3.add_op("Mul", ["scores", "sc"], ["m"])
        gb3.set_shape("aa", (1, 20, 77, 77), "float32")
        gb3.add_op("Add", ["m", "mask"], ["aa"])
        gb3.set_shape("y", (1, 20, 77, 77), "float32")
        gb3.add_op("Softmax", ["aa"], ["y"], axis=-1)
        gb3.add_output("y", (1, 20, 77, 77), "float32")
        before3 = rt.stats()["per_kind"].copy()
        y3 = rt.execute(gb3.build(), {"q": q4, "kt": k4, "sc": sc, "mask": mask})["y"]
        z = np.matmul(q4, k4).astype(np.float32) * 0.125 + mask
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        ref3 = (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)
        assert _cos(y3, ref3) > 0.9999
        assert float(np.abs(y3 - ref3).max()) < 2e-3
        st3 = rt.stats()
        assert st3["compile_calls"] == 0
        assert (st3["per_kind"].get("softmax_scale_mask_w77_r2560", 0)
                == before3.get("softmax_scale_mask_w77_r2560", 0) + 1)
        assert st3["per_kind"].get("softmax_scale_mask_w77", 0) == before3.get("softmax_scale_mask_w77", 0)
    finally:
        rt.close()

def test_norm_large_scalar_divisor_f16_safe_zero_compile():
    """Z4-25：GroupNorm/LayerNorm 大标量除数（65536/131072）拆因子链，不被近似 f16 当 inf。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261234)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for denom in (65536.0, 131072.0):
            x = _f32(rng.standard_normal((2, 512)) * (denom / 1024.0))
            y = rt._div_scalar_safe(x, denom)
            ref = (x.astype(np.float64) / denom).astype(np.float32)
            assert np.isfinite(y).all(), denom
            assert _cos(y, ref) > 0.9999, denom
            assert float(np.abs(y - ref).max()) < 5e-4, denom
        # 端到端 GroupNorm：inner=128*128=16384 与 256*256=65536 宽度走非桶小通道分解链
        for c, h, w_, g in ((8, 128, 128, 8), (4, 256, 256, 4)):
            x = _f32(rng.standard_normal((1, c, h, w_)))
            scale = _f32(rng.standard_normal(c) * 0.1 + 1.0)
            bias = _f32(rng.standard_normal(c) * 0.1)
            gb = GraphBuilder(f"gn_large_div_{c}_{h}")
            gb.add_input("x", (1, c, h, w_), "float32")
            gb.add_input("scale", (c,), "float32")
            gb.add_input("bias", (c,), "float32")
            gb.set_shape("y", (1, c, h, w_), "float32")
            gb.add_op("GroupNormalization", ["x", "scale", "bias"], ["y"],
                      num_groups=g, epsilon=1e-5)
            gb.add_output("y", (1, c, h, w_), "float32")
            y = rt.execute(gb.build(), {"x": x, "scale": scale, "bias": bias})["y"]
            xr = x.reshape(1, g, -1)
            mean = xr.mean(axis=2, keepdims=True)
            var = ((xr - mean) ** 2).mean(axis=2, keepdims=True)
            nr = ((xr - mean) / np.sqrt(var + 1e-5)).reshape(1, c, h, w_)
            ref = nr * scale.reshape(1, c, 1, 1) + bias.reshape(1, c, 1, 1)
            assert np.isfinite(y).all(), (c, h)
            assert _cos(y, ref) > 0.9999, (c, h)
            assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_graph_weight_f32_cache_f16_zero_compile():
    """Z4-25：f16 图常量权重按数组身份缓存 f32 副本，换权重/清缓存后跟随更新且零编译。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261235)
    x = _f32(rng.standard_normal((4, 96)) * 0.3)
    wb1 = rng.standard_normal((96, 96)).astype(np.float16) * np.float16(0.1)
    wb2 = rng.standard_normal((96, 96)).astype(np.float16) * np.float16(0.1)
    b = _f32(rng.standard_normal(96) * 0.1)

    gb = GraphBuilder("weight_f32_cache")
    gb.add_input("x", (4, 96), "float32")
    gb.add_weight("w", wb1.astype(np.float32))
    gb.set_shape("y", (4, 96), "float32")
    gb.add_op("Gemm", ["x", "w", "b"], ["y"])
    gb.add_output("y", (4, 96), "float32")
    g = gb.build()
    g.weights.update({"w": wb1, "b": b})

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        y1 = rt.execute(g, {"x": x})["y"]
        ref1 = x @ wb1.astype(np.float32) + b
        assert _cos(y1, ref1) > 0.9999
        assert float(np.abs(y1 - ref1).max()) < 2e-2
        cache = rt._weight_f32_cache
        assert len(cache) == 1
        wc1 = next(iter(cache.values()))[1]
        assert wc1.dtype == np.float32 and np.array_equal(wc1, wb1.astype(np.float32))
        # 同一 f16 权重对象重复推理命中缓存，不再整权转换
        y1b = rt.execute(g, {"x": x})["y"]
        assert len(cache) == 1 and next(iter(cache.values()))[1] is wc1
        assert np.allclose(y1, y1b, atol=1e-6)
        # 换 f16 权重对象：新建缓存，输出跟随新权重
        g.weights["w"] = wb2
        y2 = rt.execute(g, {"x": x})["y"]
        ref2 = x @ wb2.astype(np.float32) + b
        assert _cos(y2, ref2) > 0.9999
        assert float(np.abs(y2 - y1).max()) > 1e-2
        assert any(v[1] is not wc1 for v in cache.values())
        # 清缓存后重转，输出不变；原 f16 权重从未被改写
        rt.clear_weight_cache()
        assert len(cache) == 0
        y3 = rt.execute(g, {"x": x})["y"]
        assert _cos(y3, ref2) > 0.9999
        assert wb1.dtype == np.float16 and wb2.dtype == np.float16
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_graph_weight_f32_cache_evicts_when_weight_released():
    """Z18：f16 权重 f32 缓存随原数组释放立即失效，不靠 4096 上限滞留。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        w = np.ones((64, 64), dtype=np.float16)
        arr = rt._weight_f32_cached(w)
        cache = rt._weight_f32_cache
        assert len(cache) == 1 and next(iter(cache.values()))[1] is arr
        del arr
        del w
        assert len(cache) == 0
    finally:
        rt.close()


def test_softmax_div_auto_rewrite_on_zero_compile_paths():
    """Z4-36b：长 key Softmax→MatMul 在零编译通用图/TorchExportRunner 自动算后除改写。"""
    import torch
    import torch.nn as nn
    from npux.ir import GraphBuilder
    from npux.frontend.torch_export import TorchExportRunner
    from npux.zero_runtime import ZeroCompileBackend

    rng = np.random.default_rng(20261241)
    M, K, N = 4, 600, 16
    logits = _f32(rng.standard_normal((1, M, K)) * 0.7)
    v = _f32(rng.standard_normal((K, N)) * 0.2)

    # 1) 纯 IR 图谱：ZeroCompileBackend.compile 自动改写并把 Softmax 从执行图移除。
    gb = GraphBuilder("long_key_softmax_matmul")
    gb.add_input("x", (1, M, K), "float32")
    gb.add_weight("v", v)
    gb.set_shape("p", (1, M, K), "float32")
    gb.add_op("Softmax", ["x"], ["p"], axis=-1)
    gb.set_shape("y", (1, M, N), "float32")
    gb.add_op("MatMul", ["p", "v"], ["y"])
    gb.add_output("y", (1, M, N), "float32")
    g = gb.build()
    g.weights.update({"v": v})
    backend = ZeroCompileBackend(kernel_dir=KDIR)
    try:
        cg = backend.compile(g)
        assert cg.softmax_div["rewritten"] == 1
        assert "Softmax" not in {op.type for op in cg.graph.ops}
        out = cg.run({"x": logits})["y"]
        e = np.exp(logits.astype(np.float64) - logits.astype(np.float64).max(-1, keepdims=True))
        p = e / e.sum(-1, keepdims=True)
        ref = (p @ v.astype(np.float64)).astype(np.float32)
        assert _cos(out, ref) > 0.9999
        assert float(np.abs(out - ref).max()) < 2e-2
        assert backend.stats()["compile_calls"] == 0
    finally:
        backend.close()

    # 2) TorchExportRunner(zero_compile=True) 导出路径同样自动触发改写。
    class LongKeyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.v = nn.Parameter(torch.from_numpy(v.copy()))

        def forward(self, x):
            return torch.softmax(x, dim=-1) @ self.v

    torch.manual_seed(20261242)
    mod = LongKeyAttn().eval()
    xt = torch.from_numpy(logits.copy())
    with torch.no_grad():
        ref_t = mod(xt).detach().numpy()
    runner = TorchExportRunner.from_module(mod, (xt,), zero_compile=True, strict=False)
    try:
        assert runner.degraded is False
        with torch.no_grad():
            out_t = runner.run(xt).detach().numpy()
        assert _cos(out_t, ref_t) > 0.9999
        assert float(np.abs(out_t - ref_t).max()) < 2e-2
        assert any(getattr(c, "softmax_div", {}).get("rewritten") == 1
                   for c in runner.compiled.values())
        assert runner.summary()["zero_runtime"]["compile_calls"] == 0
    finally:
        runner.close()


def test_matmul_adaptive_scale_2d_and_batched_zero_compile():
    """Z4-36b：小幅度激活自适应 2 的幂缩放覆盖 2D×2D 与 batch>1 MatMul。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261243)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # 2D×2D：所有元素 ~1e-5，未缩放会被 f16 输入 flush 成全 0。
        a2 = _f32(np.full((4, 64), 1e-5))
        w2 = _f32(rng.standard_normal((64, 16)) * 0.1)
        ref2 = a2 @ w2
        gb = GraphBuilder("scale_2d")
        gb.add_input("a", (4, 64), "float32")
        gb.add_weight("w", w2)
        gb.set_shape("y", (4, 16), "float32")
        gb.add_op("MatMul", ["a", "w"], ["y"])
        gb.add_output("y", (4, 16), "float32")
        g2 = gb.build()
        g2.weights.update({"w": w2})
        y2 = rt.execute(g2, {"a": a2})["y"]
        assert _cos(y2, ref2) > 0.999
        assert float(np.abs(y2 - ref2).max()) < 1e-6

        # batch>1：2×3×64 @ 2×64×16，A 同样为 ~1e-5。
        ab = _f32(np.full((2, 3, 64), 1e-5))
        wb = _f32(rng.standard_normal((2, 64, 16)) * 0.1)
        refb = ab @ wb
        gb = GraphBuilder("scale_batched")
        gb.add_input("a", (2, 3, 64), "float32")
        gb.add_weight("w", wb)
        gb.set_shape("y", (2, 3, 16), "float32")
        gb.add_op("MatMul", ["a", "w"], ["y"])
        gb.add_output("y", (2, 3, 16), "float32")
        gb2 = gb.build()
        gb2.weights.update({"w": wb})
        yb = rt.execute(gb2, {"a": ab})["y"]
        assert yb.shape == (2, 3, 16)
        assert _cos(yb, refb) > 0.999
        assert float(np.abs(yb - refb).max()) < 1e-6
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_bind_prewarm_linear_and_plan_cache_zero_compile():
    """Z5-1：绑定期一次性 Linear 权重重排 + 静态执行计划缓存 + 换权重自动失效。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileBackend

    rng = np.random.default_rng(20261251)
    x = _f32(rng.standard_normal((1, 48)))
    # Gemm transB=1 的权重按 (N,K) C 连续存储，执行时 swapaxes 得到 (K,N)
    # F 连续视图，需要一次性转成 C 连续缓冲；预排版应在绑定阶段完成。
    w1 = _f32(rng.standard_normal((64, 48)) * 0.1)
    b = _f32(np.abs(rng.standard_normal(64)) * 0.05 + 0.01)
    gb = GraphBuilder("gemm_transb_prewarm")
    gb.add_input("x", (1, 48), "float32")
    gb.add_weight("w", w1)
    gb.add_weight("b", b)
    gb.set_shape("y", (1, 64), "float32")
    gb.set_shape("z", (1, 64), "float32")
    gb.add_op("Gemm", ["x", "w", "b"], ["y"], alpha=1.0, beta=1.0,
              transA=0, transB=1)
    gb.add_op("Relu", ["y"], ["z"])
    gb.add_output("z", (1, 64), "float32")
    g = gb.build()
    g.weights.update({"w": w1, "b": b})

    backend = ZeroCompileBackend(kernel_dir=KDIR)
    try:
        cg = backend.compile(g)
        pre = cg.prewarm
        assert pre["error"] == ""
        assert pre["weight_f32"] >= 2
        assert pre["linear_c"] >= 1
        rt = backend.get_runtime()
        assert len(rt._linear_weight_cache) >= 1
        ref = np.maximum(x @ w1.T + b, 0.0)
        y1 = cg.run({"x": x})["z"]
        assert _cos(y1, ref) > 0.9999
        assert float(np.abs(y1 - ref).max()) < 5e-3
        pc1 = getattr(cg.graph, "_zero_plan_cache", None)
        assert pc1 is not None
        y2 = cg.run({"x": x})["z"]
        pc2 = getattr(cg.graph, "_zero_plan_cache", None)
        assert pc2 is not None and pc2[1] is pc1[1]
        assert _cos(y2, y1) > 0.999999
        assert backend.stats()["compile_calls"] == 0

        # 同拓扑换权重：Linear 缓冲按新数组身份自动重建，结果跟随新权重；
        # 非标量权重值不改变静态执行计划，计划缓存保持命中。
        w2 = _f32(rng.standard_normal((64, 48)) * 0.1)
        g.weights["w"] = w2
        y3 = cg.run({"x": x})["z"]
        ref2 = np.maximum(x @ w2.T + b, 0.0)
        assert _cos(y3, ref2) > 0.9999
        assert float(np.abs(y3 - ref2).max()) < 5e-3
        assert float(np.abs(y3 - y1).max()) > 1e-3
        assert getattr(cg.graph, "_zero_plan_cache")[1] is pc1[1]
        assert backend.stats()["compile_calls"] == 0
        cg.close()
    finally:
        backend.close()


def test_z10_host_postdiv_softmax_matches_ref_and_fallback(monkeypatch):
    """Z10-1：通用 host 算后除 softmax（torch 多线程路径 + numpy 回退）数值一致。"""
    import torch
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261261)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for shape, sc in [((3, 130), 1.0), ((2, 4, 65), 0.125), ((20, 130), 0.37)]:
            x = _f32(rng.standard_normal(shape) * 2.0)
            ex, den = rt._host_postdiv_softmax(x, sc)
            xt = torch.from_numpy(x * np.float32(sc))
            ref_ex = torch.exp(xt - xt.amax(dim=-1, keepdim=True)).numpy()
            ref_den = ref_ex.sum(axis=-1, keepdims=True, dtype=np.float32)
            assert ex.shape == x.shape and den.shape == shape[:-1] + (1,)
            assert float(np.abs(ex - ref_ex).max()) < 1e-5
            assert float(np.abs(den - ref_den).max()) < 1e-4
            # 强制 torch 导入失败，验证 numpy 回退与 torch 路径一致。
            monkeypatch.setitem(sys.modules, "torch", None)
            ex_np, den_np = rt._host_postdiv_softmax(x, sc)
            monkeypatch.undo()
            assert float(np.abs(ex_np - ex).max()) < 1e-5
            assert float(np.abs(den_np - den).max()) < 1e-4
    finally:
        rt.close()


def test_z10_geglu_exact_fused_zero_compile():
    """Z10-2：精确 GEGLU 6 算子链融合为单次 geglu_exact 宽向量内核。"""
    import torch
    import torch.nn.functional as F
    from npux.frontend.torch_export import TorchExportRunner

    class _Mod(torch.nn.Module):
        def forward(self, x):
            val, gate = x.chunk(2, dim=-1)
            return val * F.gelu(gate)

    mod = _Mod().eval()
    xt = torch.randn(2, 8, 64)
    runner = TorchExportRunner.from_module(mod, (xt,), zero_compile=True, strict=False)
    try:
        assert runner.degraded is False
        with torch.no_grad():
            ref = mod(xt).detach().numpy()
            out = runner.run(xt).detach().numpy()
        cos = _cos(out, ref)
        assert cos > 0.9999
        assert float(np.abs(out - ref).max()) < 2e-2
        zr = runner.summary()["zero_runtime"]
        assert zr["compile_calls"] == 0
        # 精确 GEGLU 已融合为一个内核调用，不再出现 erf/mul/add 逐算子。
        assert zr["per_kind"].get("geglu_exact", 0) == 1
        assert "erf" not in zr["per_kind"] and "add" not in zr["per_kind"]
        assert "mul" not in zr["per_kind"]
    finally:
        runner.close()


def test_z10_large_bmm_and_linear_tiles_zero_compile():
    """Z10-3：通用大 M/N bmm 与 K=2048/640 投影 tile 对任意形状分块/尾部正确。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261262)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # B20 M512 K64 N500 -> 新 bmm_20_m512_k64_n256 分 1×2 块（N=500 尾部补零裁剪）。
        a = _f32(rng.standard_normal((20, 512, 64)) * 0.3)
        b = _f32(rng.standard_normal((20, 64, 500)) * 0.3)
        ref = a @ b
        gb = GraphBuilder("z10_bmm_large_tile")
        gb.add_input("a", (20, 512, 64), "float32")
        gb.add_weight("w", b)
        gb.set_shape("y", (20, 512, 500), "float32")
        gb.add_op("MatMul", ["a", "w"], ["y"])
        gb.add_output("y", (20, 512, 500), "float32")
        g = gb.build()
        g.weights.update({"w": b})
        before = dict(rt.stats()["per_kind"])
        y = rt.execute(g, {"a": a})["y"]
        after = rt.stats()["per_kind"]
        delta = {k: after.get(k, 0) - before.get(k, 0) for k in after}
        assert delta.get("bmm_20_m512_k64_n256", 0) == 2
        assert all(v == 0 or k.startswith("bmm_") for k, v in delta.items())
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 2e-2

        # 2D M=1500 K2040 N64：PV 形态命中新 k2048_n64（1 次/头），且 M 边缘补齐正确。
        a2 = _f32(rng.standard_normal((1500, 2040)) * 0.1)
        w2 = _f32(rng.standard_normal((2040, 64)) * 0.1)
        ref2 = a2 @ w2
        gb2 = GraphBuilder("z10_linear_pv_tile")
        gb2.add_input("a", (1500, 2040), "float32")
        gb2.add_weight("w", w2)
        gb2.set_shape("y", (1500, 64), "float32")
        gb2.add_op("MatMul", ["a", "w"], ["y"])
        gb2.add_output("y", (1500, 64), "float32")
        g2 = gb2.build()
        g2.weights.update({"w": w2})
        before = dict(rt.stats()["per_kind"])
        y2 = rt.execute(g2, {"a": a2})["y"]
        after = rt.stats()["per_kind"]
        delta = {k: after.get(k, 0) - before.get(k, 0) for k in after}
        assert delta.get("linear_mtile_k2048_n64", 0) == 2
        assert _cos(y2, ref2) > 0.9999
        assert float(np.abs(y2 - ref2).max()) < 5e-3

        # 2D M=1500 K640 N640：命中 M1024 K640 N640（2 块，第二块 476 行尾补齐）。
        a3 = _f32(rng.standard_normal((1500, 640)) * 0.2)
        w3 = _f32(rng.standard_normal((640, 640)) * 0.2)
        ref3 = a3 @ w3
        gb3 = GraphBuilder("z10_linear_proj_tile")
        gb3.add_input("a", (1500, 640), "float32")
        gb3.add_weight("w", w3)
        gb3.set_shape("y", (1500, 640), "float32")
        gb3.add_op("MatMul", ["a", "w"], ["y"])
        gb3.add_output("y", (1500, 640), "float32")
        g3 = gb3.build()
        g3.weights.update({"w": w3})
        before = dict(rt.stats()["per_kind"])
        y3 = rt.execute(g3, {"a": a3})["y"]
        after = rt.stats()["per_kind"]
        delta = {k: after.get(k, 0) - before.get(k, 0) for k in after}
        assert delta.get("linear_mtile_k640_n640", 0) == 2
        assert _cos(y3, ref3) > 0.9999
        assert float(np.abs(y3 - ref3).max()) < 5e-3
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z11_feed_copy_and_ascontiguous_fastpaths(monkeypatch):
    """Z11-1/Z11-2：大块 USM feed / 非连续 contig 快路径与 numpy 回退数值一致。"""
    from npux.zero import _feed_copy
    from npux.zero_runtime import _fast_ascontiguous

    rng = np.random.default_rng(20261263)
    # 同 dtype 大数组：torch.from_numpy 快路径 + strided 源 + numpy 回退。
    for src in [
        _f32(rng.standard_normal((512, 512))),
        _f32(rng.standard_normal((512, 1024)))[:, ::2],
    ]:
        dst = np.zeros(src.shape, np.float32)
        _feed_copy(dst, src)
        assert np.array_equal(dst, src)
        dst2 = np.zeros(src.shape, np.float32)
        monkeypatch.setitem(sys.modules, "torch", None)
        _feed_copy(dst2, src)
        monkeypatch.undo()
        assert np.array_equal(dst2, src)

    view = _f32(rng.standard_normal((256, 512))).T  # >1MB 非连续
    got = _fast_ascontiguous(view)
    assert got.flags["C_CONTIGUOUS"]
    assert np.array_equal(got, np.ascontiguousarray(view))
    monkeypatch.setitem(sys.modules, "torch", None)
    got_np = _fast_ascontiguous(view)
    monkeypatch.undo()
    assert np.array_equal(got_np, got)


def test_z11_autoscale_shortcircuit_and_inplace_softmax(monkeypatch):
    """Z11-2：amax>=0.25 不再扫描 amin；decomp softmax 原地缩放/除法保持精度。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261264)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        x = _f32(rng.standard_normal((2, 4, 65)) * 2.0)
        x_in = x.copy()
        ex, den = rt._host_postdiv_softmax(x_in, 0.125, inplace=True)
        ref_x = x.copy()
        ex_ref, den_ref = rt._host_postdiv_softmax(ref_x, 0.125, inplace=False)
        assert np.array_equal(ex, ex_ref) and np.array_equal(den, den_ref)

        # amax>=0.25 时 _matmul 不应再调用 np.min 扫一遍 amin。
        a = _f32(rng.standard_normal((10, 128, 64)))
        b = _f32(rng.standard_normal((10, 64, 128)))
        ref = a @ b
        boom = lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("np.min should be skipped when amax>=0.25"))
        monkeypatch.setattr(np, "min", boom)
        y = rt._matmul(a, b)
        monkeypatch.undo()
        assert y.shape == ref.shape
        assert _cos(y, ref) > 0.9995
        assert float(np.abs(y - ref).max()) < 2e-2

        # 显式关闭自动缩放（decomp softmax 的 ex 路径）与参考一致。
        y_no = rt._matmul(a, b, _auto_scale=False)
        assert _cos(y_no, ref) > 0.9995
        assert float(np.abs(y_no - ref).max()) < 2e-2
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z12_readonly_contig_broadcast_bmm_zero_compile(monkeypatch):
    """Z12-1：只读/广播/转置大数组走 torch contig；bmm 输出与 numpy 回退一致。"""
    import npux.zero_runtime as zrt
    from npux.zero_runtime import ZeroCompileRuntime, _fast_ascontiguous

    rng = np.random.default_rng(20261271)
    # 只读跨步视图（broadcast_to + transpose），>1MiB。
    base = _f32(rng.standard_normal((10, 64, 512)))
    ro = np.broadcast_to(base.transpose(0, 2, 1)[:, :64, :64], (10, 64, 64))
    # 用更大视图确保 >1MiB 触发 torch 路径
    big_ro = np.broadcast_to(_f32(rng.standard_normal((1, 512, 512))), (2, 512, 512))
    assert not big_ro.flags.writeable and not big_ro.flags["C_CONTIGUOUS"]
    boom = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("should use torch contiguous for large readonly view"))
    monkeypatch.setattr(zrt.np, "ascontiguousarray", boom)
    got = _fast_ascontiguous(big_ro)
    monkeypatch.undo()
    assert got.flags["C_CONTIGUOUS"] and np.array_equal(got, np.ascontiguousarray(big_ro))
    # 小/只读 / torch 缺失回退 numpy
    got_np = _fast_ascontiguous(ro)
    assert got_np.flags["C_CONTIGUOUS"] and np.array_equal(got_np, np.ascontiguousarray(ro))
    monkeypatch.setitem(sys.modules, "torch", None)
    got_fb = _fast_ascontiguous(big_ro)
    monkeypatch.undo()
    assert got_fb.flags["C_CONTIGUOUS"] and np.array_equal(got_fb, got)

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # bmm 路径：a batch=1 广播到 10（只读 broadcast 视图 >1MiB），b 为转置视图。
        a = _f32(rng.standard_normal((1, 1024, 64)) * 0.5)
        b = _f32(rng.standard_normal((10, 512, 64)) * 0.5).transpose(0, 2, 1)
        ref = a @ b
        monkeypatch.setattr(zrt.np, "ascontiguousarray", boom)
        y = rt._matmul(a, b, _auto_scale=False)
        monkeypatch.undo()
        assert y.shape == ref.shape and np.isfinite(y).all()
        assert _cos(y, ref) > 0.9995
        assert float(np.abs(y - ref).max()) < 2e-2
        monkeypatch.setitem(sys.modules, "torch", None)
        y_np = rt._matmul(a, b, _auto_scale=False)
        monkeypatch.undo()
        assert np.array_equal(y_np, y)
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z12_conv_im2col_and_layernorm_fastpaths():
    """Z12-2：大块 3×3 Conv im2col 与 LayerNorm tile 拷贝在零编译 NPU 路径数值正确。"""
    import torch
    import torch.nn.functional as F
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261272)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # C=64,H=W=32 的 3×3 same conv im2col view >1MiB，触发 torch contiguous。
        x = _f32(rng.standard_normal((1, 64, 32, 32)) * 0.5)
        w = _f32(rng.standard_normal((64, 64, 3, 3)) * 0.1)
        bias = _f32(rng.standard_normal((64,)) * 0.1)
        y = rt._conv2d([x, w, bias], {"strides": [1, 1], "pads": [1, 1, 1, 1]})
        ref = F.conv2d(torch.from_numpy(x), torch.from_numpy(w),
                       torch.from_numpy(bias), padding=1).numpy()
        assert y.shape == ref.shape and np.isfinite(y).all()
        assert _cos(y, ref) > 0.995
        assert float(np.abs(y - ref).max()) < 0.08

        # 宽 1280、512 行触发 r256 tile + _fast_copy 输入输出。
        xn = _f32(rng.standard_normal((512, 1280)) * 0.5)
        sc = _f32(rng.standard_normal((1280,)) * 0.5 + 1.0)
        bi = _f32(rng.standard_normal((1280,)) * 0.1)
        yn = rt._layernorm(xn, sc, bi, axis=-1, epsilon=1e-5)
        mean = xn.mean(axis=-1, keepdims=True)
        var = ((xn - mean) ** 2).mean(axis=-1, keepdims=True)
        refn = ((xn - mean) / np.sqrt(var + 1e-5) * sc + bi).astype(np.float32)
        assert yn.shape == refn.shape and np.isfinite(yn).all()
        assert _cos(yn, refn) > 0.999
        assert float(np.abs(yn - refn).max()) < 0.05
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z12_softmax_chunked_inplace_bitwise(monkeypatch):
    """Z12-4：原地 host softmax 分块与整块逐位一致，numpy 回退保持通用。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261273)
    shape = (8, 256, 3000)  # 6.144M 元素 > 4M，触发原地分块
    x = _f32(rng.standard_normal(shape) * 2.0)
    for scale in (0.125, 1.0):
        x_in = x.copy()
        ex, den = ZeroCompileRuntime._host_postdiv_softmax(
            x_in, scale, inplace=True)
        ex_ref, den_ref = ZeroCompileRuntime._host_postdiv_softmax(
            x.copy(), scale, inplace=False)
        assert np.array_equal(ex, ex_ref)
        assert np.array_equal(den, den_ref)
        assert np.shares_memory(ex, x_in) and np.array_equal(ex, x_in)  # 原地视图
        assert ex.shape == shape and den.shape == shape[:-1] + (1,)
        assert np.isfinite(ex).all() and np.isfinite(den).all()
    # numpy 回退（torch 缺失）与 torch 结果在数值容差内一致
    monkeypatch.setitem(sys.modules, "torch", None)
    ex_np, den_np = ZeroCompileRuntime._host_postdiv_softmax(
        x.copy(), 0.125, inplace=False)
    monkeypatch.undo()
    ex_t, den_t = ZeroCompileRuntime._host_postdiv_softmax(
        x.copy(), 0.125, inplace=False)
    assert np.allclose(ex_np, ex_t, atol=1e-5, rtol=1e-5)
    assert np.allclose(den_np, den_t, atol=1e-4, rtol=1e-5)


def test_z13_linear_out_buffer_scratch_and_batched_fallback(monkeypatch):
    """Z13-1：linear out/零/残差 scratch 分支与批量 MatMul 回退直写输出切片。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261281)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        x = _f32(rng.standard_normal((64, 64)) * 0.5)
        w = _f32(rng.standard_normal((64, 512)) * 0.2)
        bias = _f32(rng.standard_normal((512,)) * 0.5)
        acc = _f32(rng.standard_normal((64, 512)) * 0.5)
        ref0 = (x.astype(np.float64) @ w.astype(np.float64)).astype(np.float32)
        refb = (ref0 + bias).astype(np.float32)
        refa = (ref0 + acc).astype(np.float32)
        refba = (ref0 + bias + acc).astype(np.float32)

        yb = rt._linear(x, w, bias)
        assert yb.shape == (64, 512) and np.isfinite(yb).all()
        assert _cos(yb, refb) > 0.999
        assert float(np.abs(yb - refb).max()) < 5e-2
        # bias 调用后紧接着无 bias/无残差，确认复用 scratch 不会残留旧 bias。
        y0 = rt._linear(x, w)
        assert _cos(y0, ref0) > 0.999
        assert float(np.abs(y0 - ref0).max()) < 5e-2
        ya = rt._linear(x, w, None, acc=acc)
        assert _cos(ya, refa) > 0.999
        assert float(np.abs(ya - refa).max()) < 5e-2
        yba = rt._linear(x, w, bias, acc=acc)
        assert _cos(yba, refba) > 0.999
        assert float(np.abs(yba - refba).max()) < 5e-2

        # out= 直接写入调用方预分配缓冲，返回共享内存视图。
        buf = np.empty((2, 64, 512), np.float32)
        yout = rt._linear(x, w, bias, out=buf[1])
        assert np.shares_memory(yout, buf[1])
        assert np.array_equal(yout, yb)
        with pytest.raises(Exception):
            rt._linear(x, w, out=np.empty((64, 511), np.float32))
        with pytest.raises(Exception):
            rt._linear(x, w, out=buf[1].T)

        # K=512 > bmm 固定 tile 的 K 上限，触发通用批量回退；spy 确认 out= 传入。
        a = _f32(rng.standard_normal((2, 8, 512)) * 0.2)
        b = _f32(rng.standard_normal((2, 512, 4)) * 0.2)
        ref2 = np.matmul(a.astype(np.float64), b.astype(np.float64)).astype(np.float32)
        seen = []
        orig = rt._linear

        def spy(xx, ww, bias=None, relu=False, acc=None, out=None):
            seen.append(out is not None)
            return orig(xx, ww, bias, relu, acc, out)

        monkeypatch.setattr(rt, "_linear", spy)
        y2 = rt._matmul(a, b, _auto_scale=False)
        monkeypatch.undo()
        assert y2.shape == (2, 8, 4) and len(seen) == 2 and all(seen)
        assert _cos(y2, ref2) > 0.999
        assert float(np.abs(y2 - ref2).max()) < 5e-2

        # 每 batch 独立的 bias 与 residual 分支（simple_bias=False，最终 add 残差）。
        b3 = _f32(rng.standard_normal((2, 8, 4)) * 0.2)
        res = _f32(rng.standard_normal((2, 8, 4)) * 0.3)
        y3 = rt._matmul(a, b, bias=b3, acc=res, _auto_scale=False)
        ref3 = (ref2 + b3 + res).astype(np.float32)
        assert y3.shape == ref3.shape and np.isfinite(y3).all()
        assert _cos(y3, ref3) > 0.999
        assert float(np.abs(y3 - ref3).max()) < 5e-2
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z13_layernorm_tail_and_graph_readonly_feed(monkeypatch):
    """Z13-2：LayerNorm 满 tile 直喂 + 尾 tile，Graph feed 只读广播源 torch/numpy 一致。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261282)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # 600 行 = 4×128 满 tile + 88 行尾 tile，覆盖直喂与零补齐两条路径。
        xn = _f32(rng.standard_normal((600, 640)) * 0.5)
        sc = _f32(rng.standard_normal((640,)) * 0.3 + 1.0)
        bi = _f32(rng.standard_normal((640,)) * 0.1)
        yn = rt._layernorm(xn, sc, bi, axis=-1, epsilon=1e-5)
        mean = xn.mean(axis=-1, keepdims=True)
        var = ((xn - mean) ** 2).mean(axis=-1, keepdims=True)
        refn = ((xn - mean) / np.sqrt(var + 1e-5) * sc + bi).astype(np.float32)
        assert yn.shape == refn.shape and np.isfinite(yn).all()
        assert _cos(yn, refn) > 0.999
        assert float(np.abs(yn - refn).max()) < 5e-2

        # 大块只读广播源：走 torch copy_ 快路径且不修改调用方只读标志。
        x = _f32(rng.standard_normal((1024, 640)) * 0.2)
        w = _f32(rng.standard_normal((640, 640)) * 0.2)
        bias_vec = _f32(rng.standard_normal((640,)) * 0.5)
        b_ro = np.broadcast_to(bias_vec, (1024, 640))
        assert not b_ro.flags.writeable and b_ro.nbytes >= 1048576
        y1 = np.array(rt._call("linear_mtile_k640_n640", x=x, w=w, b=b_ro),
                      dtype=np.float32, copy=True)
        assert not b_ro.flags.writeable
        ref = (x.astype(np.float64) @ w.astype(np.float64)
               + bias_vec.astype(np.float64)).astype(np.float32)
        assert y1.shape == (1024, 640) and np.isfinite(y1).all()
        assert _cos(y1, ref) > 0.999
        assert float(np.abs(y1 - ref).max()) < 0.15

        # torch 缺失走 numpy 回退，结果与 torch feed 快路径逐值一致。
        monkeypatch.setitem(sys.modules, "torch", None)
        y2 = np.array(rt._call("linear_mtile_k640_n640", x=x, w=w, b=b_ro),
                      dtype=np.float32, copy=True)
        monkeypatch.undo()
        assert np.array_equal(y2, y1)
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z13_attention_pow2_prescale_and_exec_env_cache(monkeypatch):
    """Z13-2：注意力 2 的幂缩放预乘到 QK 操作数；NPUX_NO_REUSE_CL 环境只查一次。"""
    import npux.zero as zmod
    from types import SimpleNamespace
    from npux.ir import GraphBuilder
    from npux.ir.softmax_div import rewrite_softmax_matmul
    from npux.zero_runtime import (
        ZeroCompileRuntime, _is_pow2_scale, _fast_reduce_scalar)

    rng = np.random.default_rng(20261283)
    q = _f32(rng.standard_normal((1, 4, 64)) * 0.5)
    kt = _f32(rng.standard_normal((1, 64, 600)) * 0.5)
    v = _f32(rng.standard_normal((600, 64)) * 0.2)

    def _build(scale_val):
        gb = GraphBuilder(f"z13_prescale_{scale_val}")
        gb.add_input("q", (1, 4, 64), "float32")
        gb.add_input("kt", (1, 64, 600), "float32")
        gb.add_input("sc", (1,), "float32")
        gb.add_weight("v", v)
        gb.set_shape("s", (1, 4, 600), "float32")
        gb.add_op("MatMul", ["q", "kt"], ["s"])
        gb.set_shape("s2", (1, 4, 600), "float32")
        gb.add_op("Mul", ["s", "sc"], ["s2"])
        gb.set_shape("p", (1, 4, 600), "float32")
        gb.add_op("Softmax", ["s2"], ["p"], axis=-1)
        gb.set_shape("y", (1, 4, 64), "float32")
        gb.add_op("MatMul", ["p", "v"], ["y"])
        gb.add_output("y", (1, 4, 64), "float32")
        g = gb.build()
        g.weights["v"] = v
        g2, st = rewrite_softmax_matmul(g, min_key_len=512)
        assert st["rewritten"] == 1
        return g2

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        for scale_val, want_fused in ((0.125, True), (0.13, False)):
            s64 = (q.astype(np.float64) @ kt.astype(np.float64)) * scale_val
            e = np.exp(s64 - s64.max(-1, keepdims=True))
            ref = ((e / e.sum(-1, keepdims=True)) @ v.astype(np.float64)).astype(np.float32)
            seen = []
            orig = rt._matmul

            def spy(*args, **kwargs):
                seen.append(float(kwargs.get("_pre_scale", 1.0)))
                return orig(*args, **kwargs)

            monkeypatch.setattr(rt, "_matmul", spy)
            sc = _f32(np.array([scale_val], np.float32))
            out = rt.execute(_build(scale_val), {"q": q, "kt": kt, "sc": sc})["y"]
            monkeypatch.undo()
            assert out.shape == (1, 4, 64) and np.isfinite(out).all()
            assert _cos(out, ref) > 0.9999
            assert float(np.abs(out - ref).max()) < 5e-3
            if want_fused:
                assert any(abs(s - 0.125) < 1e-7 for s in seen), seen
            else:
                assert all(abs(s - 1.0) < 1e-7 for s in seen), seen
        assert _is_pow2_scale(0.125) and _is_pow2_scale(2.0)
        assert not _is_pow2_scale(0.13) and not _is_pow2_scale(0.0)
        assert not _is_pow2_scale(float("nan")) and not _is_pow2_scale(float("inf"))

        # 大数组全局 max/min：torch 与 numpy 回退结果一致（>4MiB 阈值）。
        big = _f32(rng.standard_normal((1024, 1024)) * 2.0)
        assert abs(_fast_reduce_scalar(big, "max") - float(big.max())) < 1e-5
        assert abs(_fast_reduce_scalar(big, "min") - float(big.min())) < 1e-5
        monkeypatch.setitem(sys.modules, "torch", None)
        assert _fast_reduce_scalar(big, "max") == float(big.max())
        assert _fast_reduce_scalar(big, "min") == float(big.min())
        monkeypatch.undo()
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()

    fake = SimpleNamespace(_no_reuse_cl=None)
    calls = []
    monkeypatch.setattr(zmod.os.environ, "get",
                        lambda k, default=None: calls.append(k) or "1")
    assert zmod.Graph._exec_list(fake) is None
    assert zmod.Graph._exec_list(fake) is None
    assert fake._no_reuse_cl is True and len(calls) == 1


def test_z13_norm_softmax_fast_copy_and_bmm_strided(monkeypatch):
    """Z13-5/6：归一化 softmax×2^k、快速拷贝/加法、跨步 A bmm 与逐 batch B 缓存。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import (
        ZeroCompileRuntime, _fast_add2, _fast_copy)

    rng = np.random.default_rng(20261286)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # 1) 归一化 softmax 快路径：p_scaled/S == torch/numpy softmax。
        x = _f32(rng.standard_normal((4, 700)) * 0.8)
        x_in = x.copy()
        got = rt._host_norm_softmax_scaled(x_in, 1.0, inplace=True)
        assert got is not None
        p_scaled, s_attn = got
        assert s_attn in (512.0, 1024.0, 2048.0, 4096.0)
        assert np.array_equal(x_in, p_scaled)  # inplace 直接复用 score 缓冲
        p = p_scaled / np.float32(s_attn)
        e = np.exp(x.astype(np.float64) - x.astype(np.float64).max(-1, keepdims=True))
        ref = (e / e.sum(-1, keepdims=True)).astype(np.float32)
        assert _cos(p, ref) > 0.999999
        assert float(np.abs(p - ref).max()) < 2e-6
        got_ro = rt._host_norm_softmax_scaled(x, 1.0, inplace=False)
        assert got_ro is not None and np.allclose(got_ro[0], p_scaled, atol=1e-6)
        # torch 缺失返回 None，调用方回退 _host_postdiv_softmax。
        monkeypatch.setitem(sys.modules, "torch", None)
        assert rt._host_norm_softmax_scaled(x, 1.0, inplace=False) is None
        monkeypatch.undo()

        # 2) 只读广播源 _fast_copy 与 _fast_add2 大块 torch 路径。
        big = _f32(rng.standard_normal((512, 700)) * 0.5)
        ro = np.broadcast_to(big[0], (512, 700))
        dst = np.empty((512, 700), np.float32)
        _fast_copy(dst, ro)
        assert not ro.flags.writeable and np.array_equal(dst, ro)
        dst2 = np.empty_like(big)
        _fast_add2(dst2, ro, big)
        assert np.allclose(dst2, ro + big, atol=1e-6)

        # 3) 跨步 A 的 bmm（A[0] 零拷贝视图直接拷入 bx），与 numpy 参考一致。
        abase = np.ascontiguousarray(
            rng.standard_normal((1, 64, 4)) * 0.3, dtype=np.float32)
        A = abase.transpose(0, 2, 1)  # shape (1,4,64), 非连续
        assert A.shape == (1, 4, 64) and not A.flags["C_CONTIGUOUS"]
        B = _f32(rng.standard_normal((1, 64, 64)) * 0.2)
        y = rt._matmul(A, B, _auto_scale=False)
        refy = (A[0].astype(np.float64) @ B[0].astype(np.float64)).astype(np.float32)
        assert y.shape == (1, 4, 64) and _cos(y, refy) > 0.999

        # 4) 逐 batch 回退前 B 统一转连续并命中 _contig_matmul_b 缓存。
        a2 = _f32(rng.standard_normal((2, 8, 512)) * 0.2)
        bbase = np.ascontiguousarray(
            rng.standard_normal((2, 4, 512)) * 0.2, dtype=np.float32)
        b2 = bbase.transpose(0, 2, 1)  # (2,512,4) 非连续
        calls = []
        orig = rt._contig_matmul_b

        def spy(arr):
            calls.append(tuple(arr.shape))
            return orig(arr)

        monkeypatch.setattr(rt, "_contig_matmul_b", spy)
        y2 = rt._matmul(a2, b2, _auto_scale=False)
        monkeypatch.undo()
        ref2 = np.matmul(a2.astype(np.float64), b2.astype(np.float64)).astype(np.float32)
        assert calls == [(2, 512, 4)], calls
        assert y2.shape == (2, 8, 4) and _cos(y2, ref2) > 0.999

        # 5) execute(copy=True)：透传输入视图必须复制隔离；自有新数组正确返回。
        gb = GraphBuilder("z13_exec_copy_isolation")
        gb.add_input("x", (2, 3), "float32")
        gb.add_op("Relu", ["x"], ["y"])
        gb.add_output("y", (2, 3), "float32")
        g = gb.build()
        xin = _f32(np.array([[-1.0, 2.0, 3.0], [4.0, -5.0, 6.0]], np.float32))
        out = rt.execute(g, {"x": xin}, copy=True)["y"]
        assert np.array_equal(out, np.maximum(xin, 0.0))
        assert out.dtype == np.float32 and out.shape == (2, 3)
        assert xin[0, 1] == 2.0
        out[0, 1] = 99.0
        assert xin[0, 1] == 2.0 and not np.shares_memory(out, xin)
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_bf16_activation_rounding_fastpath_and_numpy_fallback(monkeypatch):
    """BF16 语义模拟：逐算子输出 RNE 舍入，torch 与 numpy 回退逐位一致。"""
    from npux.ir import GraphBuilder
    from npux.zero_runtime import ZeroCompileRuntime, _bf16_round_f32

    rng = np.random.default_rng(20261229)
    x0 = _f32(rng.standard_normal((64, 128)) * 2.0)
    # 覆盖舍入到偶数、尾数进位、极小/极大有限值与特殊值。
    edge = np.array([
        0.0, -0.0, 1.0, 1.0 + 2.0 ** -8, 1.0 + 3.0 * 2.0 ** -8,
        3.38953139e38, -3.38953139e38, np.inf, -np.inf, np.nan,
    ], dtype=np.float32)
    arr = _f32(np.concatenate([x0.reshape(-1), edge]))
    ref = _bf16_round_f32(arr.copy())
    # 非连续/只读输入可处理且不修改原数组。
    ro = x0.copy()
    ro.setflags(write=False)
    ref_ro = _bf16_round_f32(ro)
    assert np.array_equal(ref_ro, _bf16_round_f32(x0))
    assert not ro.flags.writeable
    # Z17：正步长跨步视图与负步长视图都必须保持形状与逐位结果一致。
    nc = x0.T
    assert np.array_equal(_bf16_round_f32(nc), _bf16_round_f32(nc.copy()))
    neg = x0[:, ::-1]
    assert np.array_equal(_bf16_round_f32(neg), _bf16_round_f32(neg.copy()))
    monkeypatch.setitem(sys.modules, "torch", None)
    ref_np = _bf16_round_f32(arr)
    monkeypatch.undo()
    fin = ~np.isnan(arr)
    assert np.array_equal(ref_np[fin], ref[fin])
    assert np.array_equal(np.isnan(ref_np), np.isnan(ref))

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        gb = GraphBuilder("z13_bf16_round_exec")
        gb.add_input("a", (64, 128), "float32")
        gb.add_input("b", (64, 128), "float32")
        gb.add_op("Add", ["a", "b"], ["y"])
        gb.add_output("y", (64, 128), "float32")
        g = gb.build()
        a = _f32(rng.standard_normal((64, 128)) * 0.7)
        b = _f32(rng.standard_normal((64, 128)) * 0.7)
        a_before, b_before = a.copy(), b.copy()
        y_f32 = rt.execute(g, {"a": a, "b": b}, bf16_round=False)["y"]
        y_ref = _bf16_round_f32(y_f32)
        y = rt.execute(g, {"a": a, "b": b}, bf16_round=True)["y"]
        assert np.array_equal(y, y_ref)
        assert np.array_equal(_bf16_round_f32(y), y)  # 已是 BF16 可表示值
        assert np.array_equal(a, a_before) and np.array_equal(b, b_before)
        assert np.allclose(y_f32, a + b, atol=5e-3, rtol=5e-3)
        # 默认零开销路径：未开启时与显式 False 一致。
        y_def = rt.execute(g, {"a": a, "b": b})["y"]
        assert np.array_equal(y_def, y_f32)
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()

def test_bf16_inplace_round_guard_and_protected_vals():
    """Z18：独占新输出可原地 BF16 舍入；输入/权重/视图保护走拷贝，不污染原值。"""
    from npux.zero_runtime import _ProtectedVals, _bf16_round_f32

    base = _f32(np.arange(64, dtype=np.float32).reshape(8, 8) * 0.37)
    vals = _ProtectedVals()
    vals["a"] = base

    fresh = np.empty((8, 8), dtype=np.float32)
    fresh[:] = base + 0.125
    assert vals.allows_inplace(fresh)
    assert not vals.allows_inplace(base)
    # 连续别名视图/只读数组/非连续/非 f32 一律不允许原地舍入。
    alias = base.reshape(64).reshape(8, 8)
    assert not vals.allows_inplace(alias)
    ro = fresh.copy()
    ro.setflags(write=False)
    assert not vals.allows_inplace(ro)
    assert not vals.allows_inplace(fresh[:, ::2])
    assert not vals.allows_inplace(fresh.astype(np.float16))
    # 相邻但不重叠的区间允许；vals.update 的数组也会被保护。
    vals.update({"b": base + 1.0, "fresh": fresh})
    assert not vals.allows_inplace(fresh)
    # Z41-21：删除立即释放区间保护（不再等下次查询整表重建）。
    vals.pop("fresh")
    assert vals.allows_inplace(fresh)
    adjacent = np.empty_like(fresh)
    assert vals.allows_inplace(adjacent)

    # 原地舍入结果与拷贝路径逐位一致，且返回同一个对象。
    ref = _bf16_round_f32(adjacent.copy())
    out = _bf16_round_f32(adjacent, inplace=True)
    assert out is adjacent
    assert np.array_equal(out, ref)


def test_z14_static_feed_skip_and_single_k_linear_reorder():
    """Z14：单 K-tile 线性层 n0 外层重用 w/b，静态 feed 缓存跳过重复拷贝且跨会话失效。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(1414)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        x = _f32(rng.standard_normal((4096, 256)))
        w = _f32(rng.standard_normal((256, 64)) * 0.1)
        b = _f32(rng.standard_normal(64) * 0.05)
        rt._feed_session = object()
        y = rt._linear(x, w, b)
        ref = x @ w + b
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 5e-3
        hits = sum(g._static_feed_hits for g, _ in rt._graphs.values())
        skipped = sum(g._static_feed_bytes for g, _ in rt._graphs.values())
        assert hits > 0 and skipped > 0
        # 标量 bias 走零拷贝广播视图，同样应得到正确结果（而非全零/脏数据）。
        rt._feed_session = object()
        ys = rt._linear(x, w, np.float32(0.125))
        assert _cos(ys, x @ w + np.float32(0.125)) > 0.9999
        # 新 execute 会话必须重新送权重，不能沿用上一会话的静态缓存。
        w2 = _f32(rng.standard_normal((256, 64)) * 0.1)
        rt._feed_session = object()
        y2 = rt._linear(x, w2, b)
        assert _cos(y2, x @ w2 + b) > 0.9999
        assert float(np.abs(y2 - (x @ w2 + b)).max()) < 5e-3
        # Z14-2：多 K-tile 线性层按 (n_tile, k_tile) 开图槽位，跨 M 行块复用权重端口。
        xm = _f32(rng.standard_normal((2048, 1280)))
        wm = _f32(rng.standard_normal((1280, 128)) * 0.05)
        bm = _f32(rng.standard_normal(128) * 0.05)
        rt._feed_session = object()
        ym = rt._linear(xm, wm, bm)
        assert _cos(ym, xm @ wm + bm) > 0.9999
        assert float(np.abs(ym - (xm @ wm + bm)).max()) < 5e-2
        assert any(isinstance(k, tuple) for k in rt._graphs)
        hits2 = sum(g._static_feed_hits for g, _ in rt._graphs.values())
        skipped2 = sum(g._static_feed_bytes for g, _ in rt._graphs.values())
        assert hits2 > hits and skipped2 > skipped
        # Z14-6：多 K 槽位通过外部绑定把上一槽输出 USM 直接接到下一槽 b 输入，
        # 前驱图被钉住不可驱逐；再次调用（不同 bias + 尾块 ReLU）仍读到新部分和。
        assert rt._graph_pinned and rt._graph_dep
        bm2 = _f32(-0.7 * bm + 0.01)
        ym2 = rt._linear(xm, wm, bm2, relu=True)
        ref2 = np.maximum(xm @ wm + bm2, 0.0)
        assert _cos(ym2, ref2) > 0.9999
        assert float(np.abs(ym2 - ref2).max()) < 5e-2
        # Z14 回归：同会话内静态 w 后若同图槽被非静态源（如 N 尾块 scratch）
        # 覆盖，缓存必须失效；随后再用原静态 w 不能误跳过拷贝读到脏数据。
        xf = _f32(rng.standard_normal((2048, 1280)))
        wf = _f32(rng.standard_normal((1280, 1280)) * 0.03)
        bf = _f32(rng.standard_normal(1280) * 0.03)
        wt = _f32(rng.standard_normal((1280, 1200)) * 0.03)
        btail = _f32(rng.standard_normal(1200) * 0.03)
        rt._feed_session = object()
        yf1 = rt._linear(xf, wf, bf)
        ytail = rt._linear(xf, wt, btail)
        yf2 = rt._linear(xf, wf, bf)
        assert _cos(yf1, yf2) > 0.999999
        assert float(np.abs(yf1 - yf2).max()) == 0.0
        # (2048,1280)×(1280,1280) 是 r0 外层 n0 内层的激活复用分支：多 N 块
        # 共享同一 x 源，静态缓存应记录在 x 端口而不是 w 端口。
        assert any("x" in g._static_feed_cache for g, _ in rt._graphs.values())
        assert _cos(ytail, xf @ wt + btail) > 0.9999
        assert _cos(yf2, xf @ wf + bf) > 0.9999
    finally:
        rt.close()

def test_z34_graph_input_array_and_prefilled_run():
    """Z34：Graph.input_array 返回 USM 输入视图，prefilled 跳过host拷贝但做校验并清静态缓存。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        g, rec = rt._kernel_graph("add")
        a = g.input_array("a")
        b = g.input_array("b")
        assert a.shape == tuple(rec["inputs"]["a"])
        assert b.shape == tuple(rec["inputs"]["b"])
        a[...] = 1.5
        b[...] = 2.25
        res = g.run({}, copy=False, prefilled=("a", "b"))
        out = np.asarray(next(iter(res.values())), np.float32)
        assert np.allclose(out, 3.75)
        # 直接改 USM 端口后再次 prefilled，内核必须读到新值。
        a[...] = -4.0
        res = g.run({}, copy=False, prefilled=("a", "b"))
        assert np.allclose(np.asarray(next(iter(res.values()))), -1.75)
        with pytest.raises(KeyError):
            g.input_array("missing")
        with pytest.raises(KeyError):
            g.run({}, copy=False, prefilled=("missing",))
        with pytest.raises(ValueError):
            g.run({"a": a.copy()}, copy=False, prefilled=("a",))
        # prefilled 端口若恰好命中旧静态缓存，必须作废以免误跳过后续 feed。
        g._static_feed_cache["a"] = (object(), ("stale",))
        g.run({"b": b.copy()}, copy=False, prefilled=("a",))
        assert "a" not in g._static_feed_cache
    finally:
        rt.close()


def test_z34_usm_direct_hot_paths_and_resize(monkeypatch):
    """Z34：scalar/wide affine、GN 统计、tiled Conv 走 USM 直写；nearest 上采样快路径与回退一致。"""
    from npux.zero import Graph
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261234)
    orig_run = Graph.run
    prefilled_calls = []

    def spy_run(self, feeds, *args, **kwargs):
        pf = kwargs.get("prefilled")
        if pf:
            prefilled_calls.append(tuple(pf))
        return orig_run(self, feeds, *args, **kwargs)

    monkeypatch.setattr(Graph, "run", spy_run)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        # 1) scalar affine+SiLU：空间维恰好 512K，逐通道直写 USM（c=3 次）。
        x = _f32(rng.standard_normal((1, 3, 512, 1024)) * 0.5)
        sc = _f32(np.array([0.7, -0.3, 1.1], np.float32))
        bi = _f32(np.array([0.2, 0.05, -0.4], np.float32))
        n0 = len(prefilled_calls)
        y = rt._scalar_affine_silu(x, sc, bi)
        assert y is not None and y.shape == x.shape
        assert len(prefilled_calls) - n0 >= 3
        assert all(pf == ("x", "scale", "bias") for pf in prefilled_calls[n0:])
        ref = x.reshape(3, 524288) * sc[:, None] + bi[:, None]
        ref = (ref / (1.0 + np.exp(-ref))).reshape(x.shape)
        assert _cos(y, ref) > 0.9999
        assert float(np.abs(y - ref).max()) < 5e-3

        # 2) wide affine 小张量（<65536）仍走广播内核 scale/bias 直写 USM；
        #    大张量（>=65536）Z41-16 起走 host torch 精确快路径，不再触发 NPU Graph。
        xw = _f32(rng.standard_normal((1, 2, 64, 64)) * 0.4)
        sw = _f32(rng.standard_normal((1, 2, 1, 1)) * 0.3 + 1.0)
        bw = _f32(rng.standard_normal((1, 1, 1, 1)) * 0.1)
        n0 = len(prefilled_calls)
        yw = rt._wide_affine(xw, sw, bw)

        assert yw.shape == xw.shape
        assert len(prefilled_calls) > n0
        assert all(pf == ("x", "scale", "bias") for pf in prefilled_calls[n0:])
        refw = xw * sw + bw
        assert _cos(yw, refw) > 0.9999
        assert float(np.abs(yw - refw).max()) < 5e-3

        xl = _f32(rng.standard_normal((1, 2, 300, 300)) * 0.4)
        n1 = len(prefilled_calls)
        yl = rt._wide_affine(xl, sw, bw)
        assert yl.shape == xl.shape
        assert len(prefilled_calls) == n1
        refl = xl * sw + bw
        assert _cos(yl, refl) > 0.999999
        assert float(np.abs(yl - refl).max()) < 1e-5

        # 3) GroupNorm 统计：gn_sum/gn_stats 两趟均直写 USM（含非整块尾块）。
        n0 = len(prefilled_calls)
        work = _f32(rng.standard_normal((1, 2, 64)) * 0.8 + 0.15)
        inv_gn = _f32(np.array([[[0.5]], [[0.125]]], np.float32))
        mean_raw, var_raw = rt._gn_stats_mrow(work, inv_gn)
        assert len(prefilled_calls) - n0 >= 2
        assert prefilled_calls[n0] == ("x", "scale")
        assert prefilled_calls[n0 + 1] == ("x", "scale", "mean")
        # 内核返回反缩放后的原始均值/方差：与直接对 work 统计对齐。
        assert np.allclose(mean_raw, work.mean(axis=2), rtol=5e-3, atol=5e-3)
        assert np.allclose(var_raw, work.var(axis=2), rtol=1e-2, atol=1e-2)

        # 3b) 大张量 GN 统计走 host torch 快路径（>=65536），不进 NPU Graph。
        work_l = _f32(rng.standard_normal((1, 2, 40000)) * 0.8 + 0.15)
        n2 = len(prefilled_calls)
        mean_l, var_l = rt._gn_stats_mrow(work_l, inv_gn)
        assert len(prefilled_calls) == n2
        assert np.allclose(mean_l, work_l.mean(axis=2), rtol=1e-5, atol=1e-5)
        assert np.allclose(var_l, work_l.var(axis=2), rtol=1e-5, atol=1e-5)

        # 4) tiled Conv 带残差：画布直接使用 USM 输入端口（32×33 小图按代价模型选单桶覆盖，至少 1 次 USM 预填）。
        xc = _f32(rng.standard_normal((1, 512, 32, 33)) * 0.1)
        wc = _f32(rng.standard_normal((512, 512, 1, 1)) * 0.04)
        bc = _f32(rng.standard_normal(512) * 0.05)
        rc = _f32(rng.standard_normal((1, 512, 32, 33)) * 0.2)
        n0 = len(prefilled_calls)
        yc = rt._conv2d(
            [xc, wc, bc],
            {"strides": [1, 1], "dilations": [1, 1], "pads": [0, 0, 0, 0]},
            residual=rc,
        )
        assert len(prefilled_calls) - n0 >= 1
        assert all(pf == ("x", "r") for pf in prefilled_calls[n0:])
        # OIHW 1x1 卷积等价于逐像素线性；用 float64 计算参考避免累积误差。
        refc = (xc.astype(np.float64).transpose(0, 2, 3, 1).reshape(-1, 512)
                @ wc[:, :, 0, 0].astype(np.float64).T
                + bc.astype(np.float64)
                + rc.astype(np.float64).transpose(0, 2, 3, 1).reshape(-1, 512))
        refc = refc.reshape(1, 32, 33, 512).transpose(0, 3, 1, 2).astype(np.float32)
        assert _cos(yc, refc) > 0.999
        assert float(np.abs(yc - refc).max()) < 0.05

        # 5) Resize nearest 整数倍 4D 快路径，torch 缺失时逐位等价回退。
        xr = _f32(rng.standard_normal((1, 2, 9, 11)))
        attrs = {"mode": "nearest", "coordinate_transformation_mode": "asymmetric",
                 "nearest_mode": "floor"}
        yr = rt._resize([xr, _f32([1.0, 1.0, 2.0, 2.0])], attrs)
        refr = np.repeat(np.repeat(xr, 2, axis=2), 2, axis=3)
        assert yr.shape == refr.shape and np.array_equal(yr, refr)
        monkeypatch.setitem(sys.modules, "torch", None)
        yr2 = rt._resize([xr, _f32([1.0, 1.0, 2.0, 2.0])], attrs)
        monkeypatch.undo()
        assert yr2.shape == refr.shape and np.array_equal(yr2, refr)
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()

def test_z38_affine_silu_conv_tiled_usm_and_boundary(monkeypatch):
    """Z38：GroupNorm 折叠 affine+SiLU 融入 tiled Conv（含/不含残差），边界画布激活后必须等价零填充。"""
    import torch
    from npux.zero import Graph
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261238)
    orig_run = Graph.run
    prefilled_calls = []

    def spy_run(self, feeds, *args, **kwargs):
        pf = kwargs.get("prefilled")
        if pf:
            prefilled_calls.append(tuple(pf))
        return orig_run(self, feeds, *args, **kwargs)

    monkeypatch.setattr(Graph, "run", spy_run)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        C = O = 512
        H, W = 64, 66  # S64/T62 → 2×2 tiles，覆盖上下左右边界条带
        xs = (1, C, H, W)
        ys = (1, O, H, W)
        x = _f32(rng.standard_normal(xs) * 0.5)
        gamma = _f32(1.0 + rng.standard_normal(C) * 0.2)
        beta = _f32(rng.standard_normal(C) * 0.15)
        w = _f32(rng.standard_normal((O, C, 3, 3)) * 0.02)
        cb = _f32(rng.standard_normal(O) * 0.1 + 0.3)
        res = _f32(rng.standard_normal(ys) * 0.3)
        attrs = {"num_groups": 32, "epsilon": 1e-6}
        _earr, eff, badj = rt._group_norm_affine_params(
            [x, gamma, beta], attrs)
        pre = torch.from_numpy(x) * torch.from_numpy(eff) + torch.from_numpy(badj)
        act = torch.nn.functional.silu(pre)
        base = torch.nn.functional.conv2d(
            act, torch.from_numpy(w), torch.from_numpy(cb), padding=1).numpy()

        for use_res in (False, True):
            n0 = len(prefilled_calls)
            y = rt._conv2d_tiled_native(
                x, w, cb, res if use_res else None, O, C, 3, 3, 1,
                affine=(eff, badj))
            assert y is not None and y.shape == ys
            assert len(prefilled_calls) - n0 >= 1
            exp_pf = ("x", "scale", "bias", "r") if use_res else ("x", "scale", "bias")
            assert all(pf == exp_pf for pf in prefilled_calls[n0:])
            ref = base + res if use_res else base
            assert _cos(y, ref) > 0.9999
            assert float(np.abs(y - ref).max()) < 0.02
            assert float(np.abs(y - ref).mean()) < 1e-3
            # 重点核对边界像素（零填充激活后应保持 0，而非 SiLU(bias)）。
            edge = np.concatenate([y[:, :, 0, :], y[:, :, -1, :],
                                   y[:, :, :, 0], y[:, :, :, -1]], axis=2)
            e_ref = np.concatenate([ref[:, :, 0, :], ref[:, :, -1, :],
                                    ref[:, :, :, 0], ref[:, :, :, -1]], axis=2)
            assert _cos(edge, e_ref) > 0.9999
            assert float(np.abs(edge - e_ref).max()) < 0.02
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z41_18_maskless_qk_bias_attention_matches_mask():
    """Z41-18：无 mask Add 的 Q/K 额外维掩码注意力与带 mask SM 内核输出一致。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261218)
    b, mq, nk, d, m, n = 20, 1024, 2048, 64, 510, 510
    q = _f32(rng.standard_normal((1, b, m, d)) * 0.125)
    k = _f32(rng.standard_normal((1, b, n, d)) * 0.35)
    v = _f32(rng.standard_normal((1, b, n, d)) * 0.35)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        kind_mask = "flash_attn_sm_b20_m1024_n2048_d64"
        kind_sml = "flash_attn_sml_b20_m1024_n2048_d64"
        assert (kind_sml, mq) in rt._flash_sm_l_opts[(b, d)][nk]
        vals = {"q": q, "kt": k, "v": v}
        base = {
            "heads": b, "mq": mq, "nk": nk, "sm": True, "q": "q",
            "kt": "kt", "v": "v", "scale_name": None, "out_name": "y",
            "out_shape": (1, b, m, d),
        }
        plan_mask = dict(base, kind=kind_mask)
        plan_sml = dict(base, kind=kind_sml, sm_l=True,
                        fallback_kind=kind_mask, fallback_mq=mq)
        ym = rt._exec_flash_attention(plan_mask, vals)
        yl = rt._exec_flash_attention(plan_sml, vals)
        assert np.isfinite(yl).all()
        # 补零 key 的 -BIG 与 -1e30 mask 在 Softmax 内都下溢为 0，输出应逐位一致。
        assert np.array_equal(ym, yl)
        pk = rt.stats()["per_kind"]
        assert pk.get(kind_sml) == 1 and pk.get(kind_mask) == 1
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z41_20_f16_attention_large_tile_matches_f32():
    """Z41-20：b10 长序列 f16 大 query tile 注意力与 f32 sml 输出一致。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261220)
    h, m, n, d, nk = 10, 600, 600, 64, 8192
    mq_f32, mq_f16 = 512, 1024
    q = _f32(rng.standard_normal((1, h, m, d)) * 0.125)
    k = _f32(rng.standard_normal((1, h, n, d)) * 0.35)
    v = _f32(rng.standard_normal((1, h, n, d)) * 0.35)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        kind32 = "flash_attn_sml_b10_m512_n8192_d64"
        kind16 = "flash_attn_sml_b10_m1024_n8192_d64_f16"
        fb32 = "flash_attn_sm_b10_m512_n8192_d64"
        assert (kind32, mq_f32) in rt._flash_sm_l_opts[(h, d)][nk]
        assert (kind16, mq_f16) in rt._flash_sm_l16_opts[(h, d)][nk]
        vals = {"q": q, "kt": k, "v": v}
        base = {
            "heads": h, "nk": nk, "sm": True, "q": "q", "kt": "kt",
            "v": "v", "scale_name": None, "out_name": "y",
            "out_shape": (1, h, m, d),
        }
        p32 = dict(base, kind=kind32, mq=mq_f32, sm_l=True, sm_l16=False,
                   fallback_kind=fb32, fallback_mq=mq_f32)
        p16 = dict(base, kind=kind16, mq=mq_f16, sm_l=True, sm_l16=True,
                   fallback_kind=fb32, fallback_mq=mq_f32)
        y32 = rt._exec_flash_attention(p32, vals)
        y16 = rt._exec_flash_attention(p16, vals)
        assert y16.shape == y32.shape and np.isfinite(y16).all()
        a = y32.astype(np.float64).ravel()
        b = y16.astype(np.float64).ravel()
        cos = float(a @ b / np.sqrt((a @ a) * (b @ b)))
        assert cos > 0.99999
        assert float(np.abs(a - b).max()) < 2e-3
        pk = rt.stats()["per_kind"]
        assert pk.get(kind16) == 1
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z41_21_b20_mq2048_matches_mq1024():
    """Z41-21：b20 长序列 f32 mq2048 单大 tile 与 mq1024 分块输出一致。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261221)
    h, m, n, d, nk = 20, 1500, 1500, 64, 2048
    q = _f32(rng.standard_normal((1, h, m, d)) * 0.15)
    k = _f32(rng.standard_normal((1, h, n, d)) * 0.35)
    v = _f32(rng.standard_normal((1, h, n, d)) * 0.35)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        kind1 = "flash_attn_sml_b20_m1024_n2048_d64"
        kind2 = "flash_attn_sml_b20_m2048_n2048_d64"
        fb = "flash_attn_sm_b20_m1024_n2048_d64"
        opts = rt._flash_sm_l_opts[(h, d)][nk]
        assert (kind1, 1024) in opts and (kind2, 2048) in opts
        vals = {"q": q, "kt": k, "v": v}
        base = {
            "heads": h, "nk": nk, "sm": True, "q": "q", "kt": "kt",
            "v": "v", "scale_name": None, "out_name": "y",
            "out_shape": (1, h, m, d),
        }
        p1 = dict(base, kind=kind1, mq=1024, sm_l=True, sm_l16=False,
                  fallback_kind=fb, fallback_mq=1024)
        p2 = dict(base, kind=kind2, mq=2048, sm_l=True, sm_l16=False,
                  fallback_kind=fb, fallback_mq=1024)
        y1 = rt._exec_flash_attention(p1, vals)
        y2 = rt._exec_flash_attention(p2, vals)
        assert y2.shape == y1.shape and np.isfinite(y2).all()
        a = y1.astype(np.float64).ravel()
        b = y2.astype(np.float64).ravel()
        cos = float(a @ b / np.sqrt((a @ a) * (b @ b)))
        assert cos > 0.99999
        assert float(np.abs(a - b).max()) < 2e-3
        pk = rt.stats()["per_kind"]
        assert pk.get(kind2) == 1 and pk.get(kind1) == 2
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()


def test_z41_22_flash_kv_cache_reuse_and_invalidate():
    """Z41-22：同 fgraph 同 K/V 在不同 query 块间跳过重写，结果与冷写入一致。"""
    from npux.zero_runtime import ZeroCompileRuntime

    rng = np.random.default_rng(20261222)
    h, m, n, d, nk = 20, 600, 900, 64, 2048
    q1 = _f32(rng.standard_normal((1, h, m, d)) * 0.2)
    q2 = _f32(rng.standard_normal((1, h, m, d)) * 0.2)
    k1 = _f32(rng.standard_normal((1, h, n, d)) * 0.3)
    v1 = _f32(rng.standard_normal((1, h, n, d)) * 0.3)
    k2 = _f32(rng.standard_normal((1, h, n, d)) * 0.3)
    rt = ZeroCompileRuntime(kernel_dir=KDIR)
    try:
        kind = "flash_attn_sml_b20_m1024_n2048_d64"
        fb = "flash_attn_sm_b20_m1024_n2048_d64"
        opts = rt._flash_sm_l_opts[(h, d)][nk]
        assert any(k == kind for k, _mq in opts)
        plan = {
            "heads": h, "nk": nk, "sm": True, "q": "q", "kt": "kt",
            "v": "v", "scale_name": None, "out_name": "y",
            "out_shape": (1, h, m, d), "kind": kind, "mq": 1024,
            "sm_l": True, "sm_l16": False,
            "fallback_kind": fb, "fallback_mq": 1024,
        }
        vals = {"q": q1, "kt": k1, "v": v1}
        y1 = rt._exec_flash_attention(plan, vals)
        ent = rt._flash_kv_cache.get(kind)
        assert ent is not None and ent[1]() is k1 and ent[2]() is v1
        # 同 K/V 新 query：命中缓存跳过 K/V 重写，结果须与清缓存冷写入一致。
        vals["q"] = q2
        y2 = rt._exec_flash_attention(plan, vals)
        rt._flash_kv_cache.clear()
        y2_cold = rt._exec_flash_attention(plan, vals)
        assert np.array_equal(y2, y2_cold)
        assert rt._flash_kv_cache[kind][1]() is k1
        # 换 K 数组：缓存必须失效并重写，结果与新 K 的冷写入一致。
        vals2 = {"q": q1, "kt": k2, "v": v1}
        y3 = rt._exec_flash_attention(plan, vals2)
        assert rt._flash_kv_cache[kind][1]() is k2
        rt._flash_kv_cache.clear()
        y3_cold = rt._exec_flash_attention(plan, vals2)
        assert np.array_equal(y3, y3_cold)
        assert not np.array_equal(y3, y1)
        assert np.isfinite(y1).all() and np.isfinite(y2).all()
        assert rt.stats()["compile_calls"] == 0
    finally:
        rt.close()
