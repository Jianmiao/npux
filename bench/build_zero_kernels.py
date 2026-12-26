"""开发期预编译 NPUX 零编译运行时通用算子内核库。

只在开发/打包阶段运行，产物是 ``artifacts/zero_kernels/`` 下的 blob 与 manifest。
用户侧 ``npux.zero_runtime`` 只读 manifest + blob，绝不 import vcl、绝不调用编译器。

用法：
    .\\.venv\\Scripts\\python.exe bench\\build_zero_kernels.py
    .\\.venv\\Scripts\\python.exe bench\\build_zero_kernels.py --out D:\\kernels --platform 3720
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from npux.backends.npu import NpuBackend  # noqa: E402  (开发期才允许依赖编译链路)
from npux.ir import GraphBuilder  # noqa: E402

VEC = 64
K = 64
N = 64
M_TILE = 1024  # 多行 linear 内核：一次最多 1024 行，摊薄单次命令开销（实机约 0.7ms/次）
EVEC = 65536   # 逐元素/融合仿射内核向量宽度：一次处理 65536 个元素，摊薄命令开销（SDXL VAE / ResNet18 实测综合最优档）


def _linear(gb):
    gb.add_input("x", (1, VEC), "float32")
    gb.add_input("w", (K, N), "float32")
    gb.add_input("b", (1, VEC), "float32")
    gb.set_shape("h", (1, VEC), "float32")
    gb.add_op("MatMul", ["x", "w"], ["h"])
    gb.set_shape("y", (1, VEC), "float32")
    gb.add_op("Add", ["h", "b"], ["y"])
    gb.add_output("y", (1, VEC), "float32")


def _linear_mtile(gb):
    # 固定 1024 行 tile：权重/偏置仍是运行期端口，任意权重不重编。
    gb.add_input("x", (M_TILE, VEC), "float32")
    gb.add_input("w", (K, N), "float32")
    gb.add_input("b", (M_TILE, VEC), "float32")
    gb.set_shape("h", (M_TILE, VEC), "float32")
    gb.add_op("MatMul", ["x", "w"], ["h"])
    gb.set_shape("y", (M_TILE, VEC), "float32")
    gb.add_op("Add", ["h", "b"], ["y"])
    gb.add_output("y", (M_TILE, VEC), "float32")


def _linear_tile(m, kt, nt, relu=False, bias_vec=False):
    """固定 (m, kt, nt) tile 的多行 linear 内核；权重/偏置/输入都是运行期端口。"""
    def build(gb):
        gb.add_input("x", (m, kt), "float32")
        gb.add_input("w", (kt, nt), "float32")
        # Z41-15：f16 档用 (1, nt) 向量偏置，内核内广播 Add，避免每次调用
        # 在 host 侧铺开并搬运 mt×nt 的整块偏置矩阵。
        gb.add_input("b", (1, nt) if bias_vec else (m, nt), "float32")
        gb.set_shape("h", (m, nt), "float32")
        gb.add_op("MatMul", ["x", "w"], ["h"])
        if relu:
            gb.set_shape("a", (m, nt), "float32")
            gb.add_op("Add", ["h", "b"], ["a"])
            gb.set_shape("y", (m, nt), "float32")
            gb.add_op("Relu", ["a"], ["y"])
        else:
            gb.set_shape("y", (m, nt), "float32")
            gb.add_op("Add", ["h", "b"], ["y"])
        gb.add_output("y", (m, nt), "float32")
    return build


def _linear_mtile_kn(kt, nt):
    """更大 K/N tile 的多行 linear 内核（历史 M_TILE=1024 档）。"""
    return _linear_tile(M_TILE, kt, nt, relu=False)


def _gelu_tanh_kernel(gb, evec=EVEC):
    """融合 GELU tanh 近似：y = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))。"""
    gb.add_weight("c_three", np.array([3.0], np.float32)); c_three = "c_three"
    gb.add_weight("c_c3", np.array([0.044715], np.float32)); c_c3 = "c_c3"
    gb.add_weight("c_sqrt_2_over_pi", np.array([0.7978845608028654], np.float32)); c_sqrt_2_over_pi = "c_sqrt_2_over_pi"
    gb.add_weight("c_one", np.array([1.0], np.float32)); c_one = "c_one"
    gb.add_weight("c_half", np.array([0.5], np.float32)); c_half = "c_half"
    gb.set_shape("x3", (1, evec), "float32")
    gb.add_op("Pow", ["x", c_three], ["x3"])
    gb.set_shape("t1", (1, evec), "float32")
    gb.add_op("Mul", ["x3", c_c3], ["t1"])
    gb.set_shape("t2", (1, evec), "float32")
    gb.add_op("Add", ["x", "t1"], ["t2"])
    gb.set_shape("t3", (1, evec), "float32")
    gb.add_op("Mul", ["t2", c_sqrt_2_over_pi], ["t3"])
    gb.set_shape("t4", (1, evec), "float32")
    gb.add_op("Tanh", ["t3"], ["t4"])
    gb.set_shape("t5", (1, evec), "float32")
    gb.add_op("Add", ["t4", c_one], ["t5"])
    gb.set_shape("t6", (1, evec), "float32")
    gb.add_op("Mul", ["x", "t5"], ["t6"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Mul", ["t6", c_half], ["y"])
    gb.add_output("y", (1, evec), "float32")


def _geglu_tanh_kernel(gb, evec=EVEC):
    """融合 GEGLU tanh：y = val * gelu_tanh(gate)。"""
    gb.add_weight("c_three", np.array([3.0], np.float32)); c_three = "c_three"
    gb.add_weight("c_c3", np.array([0.044715], np.float32)); c_c3 = "c_c3"
    gb.add_weight("c_sqrt_2_over_pi", np.array([0.7978845608028654], np.float32)); c_sqrt_2_over_pi = "c_sqrt_2_over_pi"
    gb.add_weight("c_one", np.array([1.0], np.float32)); c_one = "c_one"
    gb.add_weight("c_half", np.array([0.5], np.float32)); c_half = "c_half"
    gb.set_shape("x3", (1, evec), "float32")
    gb.add_op("Pow", ["gate", c_three], ["x3"])
    gb.set_shape("t1", (1, evec), "float32")
    gb.add_op("Mul", ["x3", c_c3], ["t1"])
    gb.set_shape("t2", (1, evec), "float32")
    gb.add_op("Add", ["gate", "t1"], ["t2"])
    gb.set_shape("t3", (1, evec), "float32")
    gb.add_op("Mul", ["t2", c_sqrt_2_over_pi], ["t3"])
    gb.set_shape("t4", (1, evec), "float32")
    gb.add_op("Tanh", ["t3"], ["t4"])
    gb.set_shape("t5", (1, evec), "float32")
    gb.add_op("Add", ["t4", c_one], ["t5"])
    gb.set_shape("t6", (1, evec), "float32")
    gb.add_op("Mul", ["gate", "t5"], ["t6"])
    gb.set_shape("t7", (1, evec), "float32")
    gb.add_op("Mul", ["t6", c_half], ["t7"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Mul", ["val", "t7"], ["y"])
    gb.add_output("y", (1, evec), "float32")


def _geglu_exact_kernel(gb, evec=EVEC):
    """Z10-2：融合精确 GEGLU：y = val * 0.5 * gate * (1 + erf(gate / sqrt(2)))。"""
    gb.add_weight("c_inv_sqrt2", np.array([0.7071067811865476], np.float32)); c_inv_sqrt2 = "c_inv_sqrt2"
    gb.add_weight("c_one", np.array([1.0], np.float32)); c_one = "c_one"
    gb.add_weight("c_half", np.array([0.5], np.float32)); c_half = "c_half"
    gb.set_shape("t1", (1, evec), "float32")
    gb.add_op("Mul", ["gate", c_inv_sqrt2], ["t1"])
    gb.set_shape("t2", (1, evec), "float32")
    gb.add_op("Erf", ["t1"], ["t2"])
    gb.set_shape("t3", (1, evec), "float32")
    gb.add_op("Add", ["t2", c_one], ["t3"])
    gb.set_shape("t4", (1, evec), "float32")
    gb.add_op("Mul", ["gate", "t3"], ["t4"])
    gb.set_shape("t5", (1, evec), "float32")
    gb.add_op("Mul", ["t4", c_half], ["t5"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Mul", ["val", "t5"], ["y"])
    gb.add_output("y", (1, evec), "float32")


def _sub_exp(gb, evec=EVEC):
    # y = exp(a - b)：注意力 softmax 的 (logits - max) -> exp 两步合并一趟。
    gb.add_input("a", (1, evec), "float32")
    gb.add_input("b", (1, evec), "float32")
    gb.set_shape("d", (1, evec), "float32")
    gb.add_op("Sub", ["a", "b"], ["d"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Exp", ["d"], ["y"])
    gb.add_output("y", (1, evec), "float32")


def _affine_relu(gb, evec=EVEC):
    # EVEC=1024 宽融合仿射 + ReLU：y = relu(x * scale + bias)，用于 BN+ReLU 融合。
    gb.add_input("x", (1, evec), "float32")
    gb.add_input("scale", (1, evec), "float32")
    gb.add_input("bias", (1, evec), "float32")
    gb.set_shape("h", (1, evec), "float32")
    gb.add_op("Mul", ["x", "scale"], ["h"])
    gb.set_shape("a", (1, evec), "float32")
    gb.add_op("Add", ["h", "bias"], ["a"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Relu", ["a"], ["y"])
    gb.add_output("y", (1, evec), "float32")


def _affine_silu(gb, evec=EVEC):
    # y = silu(x * scale + bias)，把 GroupNorm 的逐通道仿射与后续 SiLU 合成一趟。
    gb.add_input("x", (1, evec), "float32")
    gb.add_input("scale", (1, evec), "float32")
    gb.add_input("bias", (1, evec), "float32")
    gb.set_shape("h", (1, evec), "float32")
    gb.add_op("Mul", ["x", "scale"], ["h"])
    gb.set_shape("a", (1, evec), "float32")
    gb.add_op("Add", ["h", "bias"], ["a"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Silu", ["a"], ["y"])
    gb.add_output("y", (1, evec), "float32")


def _affine_silu_scalar(gb, evec=EVEC):
    # Z32：按通道标量 scale/bias 的融合仿射+SiLU：y = silu(x*s + b)。
    # 每通道调用一次，只读 x/写 y（不再搬运整块广播后的 scale/bias 向量），
    # 用于 GroupNorm 折入仿射后空间维接近内核宽度档的常见大张量。
    gb.add_input("x", (1, evec), "float32")
    gb.add_input("scale", (1,), "float32")
    gb.add_input("bias", (1,), "float32")
    gb.set_shape("h", (1, evec), "float32")
    gb.add_op("Mul", ["x", "scale"], ["h"])
    gb.set_shape("a", (1, evec), "float32")
    gb.add_op("Add", ["h", "bias"], ["a"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Silu", ["a"], ["y"])
    gb.add_output("y", (1, evec), "float32")


def _binary(op, evec=EVEC):
    def build(gb):
        gb.add_input("a", (1, evec), "float32")
        gb.add_input("b", (1, evec), "float32")
        gb.set_shape("y", (1, evec), "float32")
        gb.add_op(op, ["a", "b"], ["y"])
        gb.add_output("y", (1, evec), "float32")
    return build


def _unary(op, evec=EVEC, **attrs):
    def build(gb):
        gb.add_input("x", (1, evec), "float32")
        gb.set_shape("y", (1, evec), "float32")
        gb.add_op(op, ["x"], ["y"], **attrs)
        gb.add_output("y", (1, evec), "float32")
    return build


def _softmax(gb):
    gb.add_input("x", (1, VEC), "float32")
    gb.set_shape("y", (1, VEC), "float32")
    gb.add_op("Softmax", ["x"], ["y"], axis=1)
    gb.add_output("y", (1, VEC), "float32")


def _quick_gelu_kernel(gb, evec=EVEC):
    """Z4-22：融合 QuickGELU：y = x * sigmoid(s * x)（s 为运行期同形缩放端口）。"""
    gb.add_input("x", (1, evec), "float32")
    gb.add_input("s", (1, evec), "float32")
    gb.set_shape("t", (1, evec), "float32")
    gb.add_op("Mul", ["x", "s"], ["t"])
    gb.set_shape("g", (1, evec), "float32")
    gb.add_op("Sigmoid", ["t"], ["g"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Mul", ["x", "g"], ["y"])
    gb.add_output("y", (1, evec), "float32")


def _softmax_rows_scale_mask(rows, width):
    """Z4-23：融合 (x * s + mask) -> Softmax 内核（s 为运行期标量端口）。"""
    def build(gb):
        gb.add_input("x", (rows, width), "float32")
        gb.add_input("s", (1,), "float32")
        gb.add_input("m", (rows, width), "float32")
        gb.set_shape("xs", (rows, width), "float32")
        gb.add_op("Mul", ["x", "s"], ["xs"])
        gb.set_shape("xm", (rows, width), "float32")
        gb.add_op("Add", ["xs", "m"], ["xm"])
        gb.set_shape("y", (rows, width), "float32")
        gb.add_op("Softmax", ["xm"], ["y"], axis=1)
        gb.add_output("y", (rows, width), "float32")
    return build


def _softmax_rows(rows, width):
    """Z4-13：固定 (rows, width) 多行融合 Softmax 内核（axis=1）。"""
    def build(gb):
        gb.add_input("x", (rows, width), "float32")
        gb.set_shape("y", (rows, width), "float32")
        gb.add_op("Softmax", ["x"], ["y"], axis=1)
        gb.add_output("y", (rows, width), "float32")
    return build


def _softmax_rows_scale(rows, width):
    """Z4-14：多行融合 (x * s) -> Softmax 内核，s 是运行期标量端口（1 元素）。

    注意力头缩放（如 1/sqrt(head_dim)=0.125）合并进 Softmax 同一次命令，
    任意标量缩放值仍零编译；s 形状 (1,) 广播到 (rows, width)。
    """
    def build(gb):
        gb.add_input("x", (rows, width), "float32")
        gb.add_input("s", (1,), "float32")
        gb.set_shape("xs", (rows, width), "float32")
        gb.add_op("Mul", ["x", "s"], ["xs"])
        gb.set_shape("y", (rows, width), "float32")
        gb.add_op("Softmax", ["xs"], ["y"], axis=1)
        gb.add_output("y", (rows, width), "float32")
    return build


def _layernorm(gb):
    gb.add_input("x", (1, VEC), "float32")
    gb.add_input("scale", (VEC,), "float32")
    gb.add_input("bias", (VEC,), "float32")
    gb.set_shape("y", (1, VEC), "float32")
    gb.add_op("LayerNormalization", ["x", "scale", "bias"], ["y"],
              axis=-1, epsilon=1e-5)
    gb.add_output("y", (1, VEC), "float32")


# Z4-7：宽隐藏维融合 LayerNorm 内核（单次 LayerNormalization 算子处理 128 行）。
LAYERNORM_ROW_TILE = 128
LAYERNORM_WIDTHS = (32, 64, 128, 256, 512, 640, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096)


def _layernorm_rows(width, rows=LAYERNORM_ROW_TILE):
    def build(gb):
        gb.add_input("x", (rows, width), "float32")
        gb.add_input("scale", (width,), "float32")
        gb.add_input("bias", (width,), "float32")
        gb.set_shape("y", (rows, width), "float32")
        gb.add_op("LayerNormalization", ["x", "scale", "bias"], ["y"],
                  axis=-1, epsilon=1e-5)
        gb.add_output("y", (rows, width), "float32")
    return build


# Z41-2：子块级超级内核（LayerNorm+Linear / LayerNorm+QKV / LayerNorm+FFN GEGLU）。
# 均为通用算子组合，运行期按图模式与 manifest 档位匹配；未命中档位自动回退普通算子链，
# 不新增编译、不绑定具体分辨率。
def _layernorm_gemm_kernel(m, k, n, bias_vec=False):
    """LN(x) -> h @ w + b，单输出线性投影融合内核。"""
    def build(gb):
        gb.add_input("x", (m, k), "float32")
        gb.add_input("ln_s", (k,), "float32")
        gb.add_input("ln_b", (k,), "float32")
        gb.add_input("w", (k, n), "float32")
        gb.add_input("b", (1, n) if bias_vec else (m, n), "float32")
        gb.set_shape("hn", (m, k), "float32")
        gb.add_op("LayerNormalization", ["x", "ln_s", "ln_b"], ["hn"],
                  axis=-1, epsilon=1e-5)
        gb.set_shape("mm", (m, n), "float32")
        gb.add_op("MatMul", ["hn", "w"], ["mm"])
        gb.set_shape("y", (m, n), "float32")
        gb.add_op("Add", ["mm", "b"], ["y"])
        gb.add_output("y", (m, n), "float32")
    return build


def _layernorm_qkv_kernel(m, k, n, bias_vec=False):
    """LN(x) 共享归一化结果后接 q/k/v 三路线性投影（单次内核三次 GEMM）。"""
    def build(gb):
        gb.add_input("x", (m, k), "float32")
        gb.add_input("ln_s", (k,), "float32")
        gb.add_input("ln_b", (k,), "float32")
        gb.set_shape("hn", (m, k), "float32")
        gb.add_op("LayerNormalization", ["x", "ln_s", "ln_b"], ["hn"],
                  axis=-1, epsilon=1e-5)
        for tag in ("q", "k", "v"):
            gb.add_input(f"w{tag}", (k, n), "float32")
            gb.add_input(f"b{tag}", (1, n) if bias_vec else (m, n), "float32")
            gb.set_shape(f"mm{tag}", (m, n), "float32")
            gb.add_op("MatMul", ["hn", f"w{tag}"], [f"mm{tag}"])
            gb.set_shape(f"y{tag}", (m, n), "float32")
            gb.add_op("Add", [f"mm{tag}", f"b{tag}"], [f"y{tag}"])
            gb.add_output(f"y{tag}", (m, n), "float32")
    return build


def _layernorm_qkv_cat_kernel(m, k, n):
    """Z42：LN(x) 后接单次 MatMul(k, 3n)，把 Q/K/V 三路合并成一个大 N GEMM。

    权重/偏置在运行期按 [wq|wk|wv]、[bq|bk|bv] 拼接；输出 y=(m,3n)，
    按列切成三路与原三路 QKV 内核逐位一致（已实测 maxabs=0）。
    """
    def build(gb):
        gb.add_input("x", (m, k), "float32")
        gb.add_input("ln_s", (k,), "float32")
        gb.add_input("ln_b", (k,), "float32")
        gb.add_input("w", (k, 3 * n), "float32")
        gb.add_input("b", (1, 3 * n), "float32")
        gb.set_shape("hn", (m, k), "float32")
        gb.add_op("LayerNormalization", ["x", "ln_s", "ln_b"], ["hn"],
                  axis=-1, epsilon=1e-5)
        gb.set_shape("mm", (m, 3 * n), "float32")
        gb.add_op("MatMul", ["hn", "w"], ["mm"])
        gb.set_shape("y", (m, 3 * n), "float32")
        gb.add_op("Add", ["mm", "b"], ["y"])
        gb.add_output("y", (m, 3 * n), "float32")
    return build


def _layernorm_ffn_kernel(m, c, h):
    """LN -> val/gate 投影 -> 精确 GEGLU -> down 投影，整段 FFN 子块融合。"""
    def build(gb):
        gb.add_input("x", (m, c), "float32")
        gb.add_input("ln_s", (c,), "float32")
        gb.add_input("ln_b", (c,), "float32")
        gb.set_shape("hn", (m, c), "float32")
        gb.add_op("LayerNormalization", ["x", "ln_s", "ln_b"], ["hn"],
                  axis=-1, epsilon=1e-5)
        for tag in ("v", "g"):
            gb.add_input(f"w{tag}", (c, h), "float32")
            gb.add_input(f"b{tag}", (m, h), "float32")
            gb.set_shape(f"mm{tag}", (m, h), "float32")
            gb.add_op("MatMul", ["hn", f"w{tag}"], [f"mm{tag}"])
            gb.set_shape(f"p{tag}", (m, h), "float32")
            gb.add_op("Add", [f"mm{tag}", f"b{tag}"], [f"p{tag}"])
        gb.add_weight("c_inv_sqrt2", np.array([0.7071067811865476], np.float32))
        gb.add_weight("c_one", np.array([1.0], np.float32))
        gb.add_weight("c_half", np.array([0.5], np.float32))
        gb.set_shape("t1", (m, h), "float32")
        gb.add_op("Mul", ["pg", "c_inv_sqrt2"], ["t1"])
        gb.set_shape("t2", (m, h), "float32")
        gb.add_op("Erf", ["t1"], ["t2"])
        gb.set_shape("t3", (m, h), "float32")
        gb.add_op("Add", ["t2", "c_one"], ["t3"])
        gb.set_shape("t4", (m, h), "float32")
        gb.add_op("Mul", ["pg", "t3"], ["t4"])
        gb.set_shape("t5", (m, h), "float32")
        gb.add_op("Mul", ["t4", "c_half"], ["t5"])
        gb.set_shape("act", (m, h), "float32")
        gb.add_op("Mul", ["pv", "t5"], ["act"])
        gb.add_input("wd", (h, c), "float32")
        gb.add_input("bd", (m, c), "float32")
        gb.set_shape("mmd", (m, c), "float32")
        gb.add_op("MatMul", ["act", "wd"], ["mmd"])
        gb.set_shape("y", (m, c), "float32")
        gb.add_op("Add", ["mmd", "bd"], ["y"])
        gb.add_output("y", (m, c), "float32")
    return build


# Z41-3b：单次 proj MatMul(c->2h) + Slice(val/gate) + GEGLU + down MatMul，
# 直接消费线性层预排版的 (c,2h)/(h,c) 权重（零 transpose），且支持 c1280 m=512/1024。
def _layernorm_ffn2_kernel(m, c, h, residual=False, bias_vec=False):
    def build(gb):
        gb.add_input("x", (m, c), "float32")
        gb.add_input("ln_s", (c,), "float32")
        gb.add_input("ln_b", (c,), "float32")
        gb.set_shape("hn", (m, c), "float32")
        gb.add_op("LayerNormalization", ["x", "ln_s", "ln_b"], ["hn"],
                  axis=-1, epsilon=1e-5)
        gb.add_input("w_p", (c, 2 * h), "float32")
        gb.add_input("b_p", (1, 2 * h) if bias_vec else (m, 2 * h), "float32")
        gb.set_shape("mm", (m, 2 * h), "float32")
        gb.add_op("MatMul", ["hn", "w_p"], ["mm"])
        gb.set_shape("proj", (m, 2 * h), "float32")
        gb.add_op("Add", ["mm", "b_p"], ["proj"])
        for tag, st, en in (("v", 0, h), ("g", h, 2 * h)):
            gb.add_weight(f"{tag}_st", np.asarray([st], dtype=np.int64))
            gb.add_weight(f"{tag}_en", np.asarray([en], dtype=np.int64))
            gb.add_weight(f"{tag}_ax", np.asarray([1], dtype=np.int64))
            gb.add_weight(f"{tag}_sp", np.asarray([1], dtype=np.int64))
            gb.set_shape(f"p{tag}", (m, h), "float32")
            gb.add_op("Slice", ["proj", f"{tag}_st", f"{tag}_en",
                                f"{tag}_ax", f"{tag}_sp"], [f"p{tag}"])
        gb.add_weight("c_inv_sqrt2", np.array([0.7071067811865476], np.float32))
        gb.add_weight("c_one", np.array([1.0], np.float32))
        gb.add_weight("c_half", np.array([0.5], np.float32))
        gb.set_shape("t1", (m, h), "float32")
        gb.add_op("Mul", ["pg", "c_inv_sqrt2"], ["t1"])
        gb.set_shape("t2", (m, h), "float32")
        gb.add_op("Erf", ["t1"], ["t2"])
        gb.set_shape("t3", (m, h), "float32")
        gb.add_op("Add", ["t2", "c_one"], ["t3"])
        gb.set_shape("t4", (m, h), "float32")
        gb.add_op("Mul", ["pg", "t3"], ["t4"])
        gb.set_shape("t5", (m, h), "float32")
        gb.add_op("Mul", ["t4", "c_half"], ["t5"])
        gb.set_shape("act", (m, h), "float32")
        gb.add_op("Mul", ["pv", "t5"], ["act"])
        gb.add_input("w_d", (h, c), "float32")
        gb.add_input("b_d", (1, c) if bias_vec else (m, c), "float32")
        gb.set_shape("mmd", (m, c), "float32")
        gb.add_op("MatMul", ["act", "w_d"], ["mmd"])
        if residual:
            # Z41-14：FFN2 残差 Add 折入超核，省掉每层一次整张量 Add 内核。
            gb.set_shape("y0", (m, c), "float32")
            gb.add_op("Add", ["mmd", "b_d"], ["y0"])
            gb.add_input("r", (m, c), "float32")
            gb.set_shape("y", (m, c), "float32")
            gb.add_op("Add", ["y0", "r"], ["y"])
        else:
            gb.set_shape("y", (m, c), "float32")
            gb.add_op("Add", ["mmd", "b_d"], ["y"])
        gb.add_output("y", (m, c), "float32")
    return build


# Z41-3：Flash-style 融合注意力 tile 内核。
# 单次内核完成一个查询 tile（mq 行）对一段 key tile（nk 列）的
#   S = Q @ K^T (batch=heads), m = rowmax(S), P = exp(S - m), l = rowsum(P), O = P @ V
# 宿主按 online softmax 合并多个 key tile；任意 token 长度由尾部补零+mask(-1e30) 处理，
# 不绑定具体分辨率，也不物化 [H, M, N] 全量 score 到 host。
def _flash_attn_kernel(b, mq, nk, d=64):
    def build(gb):
        gb.add_input("q", (b, mq, d), "float32")
        gb.add_input("kt", (b, d, nk), "float32")
        gb.add_input("v", (b, nk, d), "float32")
        gb.add_input("mask", (1, 1, nk), "float32")
        gb.set_shape("s", (b, mq, nk), "float32")
        gb.add_op("MatMul", ["q", "kt"], ["s"])
        gb.set_shape("sm", (b, mq, nk), "float32")
        gb.add_op("Add", ["s", "mask"], ["sm"])
        gb.set_shape("mx", (b, mq, 1), "float32")
        gb.add_op("ReduceMax", ["sm"], ["mx"], axes=[2], keepdims=1)
        gb.set_shape("ds", (b, mq, nk), "float32")
        gb.add_op("Sub", ["sm", "mx"], ["ds"])
        gb.set_shape("p", (b, mq, nk), "float32")
        gb.add_op("Exp", ["ds"], ["p"])
        gb.set_shape("l", (b, mq, 1), "float32")
        gb.add_op("ReduceSum", ["p"], ["l"], axes=[2], keepdims=1)
        gb.set_shape("o", (b, mq, d), "float32")
        gb.add_op("MatMul", ["p", "v"], ["o"])
        gb.add_output("o", (b, mq, d), "float32")
        gb.add_output("mx", (b, mq, 1), "float32")
        gb.add_output("l", (b, mq, 1), "float32")
    return build


# Z4-8：常见形状的融合 GroupNorm 内核（单次 GroupNormalization 算子）。
# 精确 shape/group/eps 命中时走融合内核；其他形状自动回退运行时分解链，仍不编译。
GROUPNORM_SHAPES = (
    (1, 512, 8, 8, 32, 1e-6),
    (1, 512, 16, 16, 32, 1e-6),
    (1, 512, 32, 32, 32, 1e-6),
    (1, 256, 32, 32, 32, 1e-6),
    (1, 256, 64, 64, 32, 1e-6),
    (1, 128, 64, 64, 32, 1e-6),
    # Z4-25：ComfyUI 插件 VAE 固定 tile（Decoder latent32→256、Encoder 256→latent32）
    # 与高分辨率层对应的 GroupNorm / GroupNorm+SiLU 形状桶
    (1, 512, 64, 64, 32, 1e-6),
    (1, 512, 128, 128, 32, 1e-6),
    (1, 256, 128, 128, 32, 1e-6),
    (1, 256, 256, 256, 32, 1e-6),
    (1, 128, 128, 128, 32, 1e-6),
    (1, 128, 256, 256, 32, 1e-6),
    # Z4-21：真实 SDXL VAE Encoder 的下采样通道过渡 resnet block0 归一化形状
    (1, 128, 32, 32, 32, 1e-6),
    (1, 256, 16, 16, 32, 1e-6),
    (1, 1280, 8, 8, 32, 1e-6),
    # Z4-33：VAE decoder tile96（768px）与 tile128（1024px）各阶段 GroupNorm 形状
    (1, 512, 96, 96, 32, 1e-6),
    (1, 512, 192, 192, 32, 1e-6),
    (1, 512, 384, 384, 32, 1e-6),
    (1, 256, 384, 384, 32, 1e-6),
    (1, 256, 768, 768, 32, 1e-6),
    (1, 128, 768, 768, 32, 1e-6),
    (1, 512, 256, 256, 32, 1e-6),
    (1, 512, 512, 512, 32, 1e-6),
    (1, 256, 512, 512, 32, 1e-6),
    (1, 256, 1024, 1024, 32, 1e-6),
    (1, 128, 1024, 1024, 32, 1e-6),
    # Z4-11：SDXL UNet Down/Up stage 的 320 通道 16×16 与 latent8 首段 8×8
    (1, 320, 16, 16, 32, 1e-6),
    (1, 320, 8, 8, 32, 1e-6),
    # Z4-11：SDXL UNet Up stage 拼接后 640/960 通道 16×16
    (1, 640, 16, 16, 32, 1e-6),
    (1, 960, 16, 16, 32, 1e-6),
)


def _gn_eps_tag(eps):
    return format(float(eps), ".0e").replace("-", "m")


def _groupnorm_kind(n, c, h, w, groups, eps):
    return f"groupnorm_n{n}_c{c}_h{h}_w{w}_g{groups}_e{_gn_eps_tag(eps)}"


def _groupnorm_kernel(n, c, h, w, groups, eps, silu=False):
    def build(gb):
        gb.add_input("x", (n, c, h, w), "float32")
        gb.add_input("scale", (c,), "float32")
        gb.add_input("bias", (c,), "float32")
        if silu:
            gb.set_shape("g", (n, c, h, w), "float32")
            gb.add_op("GroupNormalization", ["x", "scale", "bias"], ["g"],
                      num_groups=groups, epsilon=eps)
            gb.set_shape("y", (n, c, h, w), "float32")
            gb.add_op("Silu", ["g"], ["y"])
        else:
            gb.set_shape("y", (n, c, h, w), "float32")
            gb.add_op("GroupNormalization", ["x", "scale", "bias"], ["y"],
                      num_groups=groups, epsilon=eps)
        gb.add_output("y", (n, c, h, w), "float32")
    return build


def _reduce_chunk(op):
    def build(gb):
        gb.add_input("x", (1, VEC), "float32")
        gb.set_shape("y", (1, 1), "float32")
        gb.add_op(op, ["x"], ["y"], axes=[1], keepdims=1)
        gb.add_output("y", (1, 1), "float32")
    return build


def _bmm_tile(b, m, kt, nt):
    """固定 batch/行/K/N tile 的 batched MatMul 内核（无 bias，权重/输入为运行期端口）。"""
    def build(gb):
        gb.add_input("x", (b, m, kt), "float32")
        gb.add_input("w", (b, kt, nt), "float32")
        gb.set_shape("y", (b, m, nt), "float32")
        gb.add_op("MatMul", ["x", "w"], ["y"])
        gb.add_output("y", (b, m, nt), "float32")
    return build


def _linear_mtile_kn_relu(kt, nt):
    """更大 K/N tile 的多行 linear + ReLU 融合内核（历史 M_TILE=1024 档）。"""
    return _linear_tile(M_TILE, kt, nt, relu=True)


def _add_relu(gb, evec=EVEC):
    gb.add_input("a", (1, evec), "float32")
    gb.add_input("b", (1, evec), "float32")
    gb.set_shape("h", (1, evec), "float32")
    gb.add_op("Add", ["a", "b"], ["h"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Relu", ["h"], ["y"])
    gb.add_output("y", (1, evec), "float32")


def _reduce_mrow(op, m=M_TILE):
    """多行归约内核：(m, VEC) 按 axis=1 归约为 (m, 1)，一次处理 m 行。"""
    def build(gb):
        gb.add_input("x", (m, VEC), "float32")
        gb.set_shape("y", (m, 1), "float32")
        gb.add_op(op, ["x"], ["y"], axes=[1], keepdims=1)
        gb.add_output("y", (m, 1), "float32")
    return build


def _affine(gb):
    # 64 宽 tile 的 y = x * scale + bias；scale/bias 都是运行期端口，
    # 由 host 在分块时按宽度/归一化系数拼好，不编进 blob。
    gb.add_input("x", (1, VEC), "float32")
    gb.add_input("scale", (1, VEC), "float32")
    gb.add_input("bias", (1, VEC), "float32")
    gb.set_shape("h", (1, VEC), "float32")
    gb.add_op("Mul", ["x", "scale"], ["h"])
    gb.set_shape("y", (1, VEC), "float32")
    gb.add_op("Add", ["h", "bias"], ["y"])
    gb.add_output("y", (1, VEC), "float32")


def _affine_wide(gb, evec=EVEC):
    # EVEC=1024 宽融合仿射内核：BN 折叠后一次完成 y = x * a + b。
    gb.add_input("x", (1, evec), "float32")
    gb.add_input("scale", (1, evec), "float32")
    gb.add_input("bias", (1, evec), "float32")
    gb.set_shape("h", (1, evec), "float32")
    gb.add_op("Mul", ["x", "scale"], ["h"])
    gb.set_shape("y", (1, evec), "float32")
    gb.add_op("Add", ["h", "bias"], ["y"])
    gb.add_output("y", (1, evec), "float32")


# key -> (IR op kind, graph builder, input port shapes, output port shape)
KERNELS = {
    "linear_f32_tile64": ("linear", _linear,
                          {"x": [1, VEC], "w": [K, N], "b": [1, VEC]}, {"y": [1, VEC]}),
    "linear_mtile_f32_m1024": ("linear_mtile", _linear_mtile,
                               {"x": [M_TILE, VEC], "w": [K, N], "b": [M_TILE, VEC]},
                               {"y": [M_TILE, VEC]}),
    "linear_mtile_f32_m1024_k256_n128": ("linear_mtile_k256_n128", _linear_mtile_kn(256, 128),
                                         {"x": [M_TILE, 256], "w": [256, 128], "b": [M_TILE, 128]},
                                         {"y": [M_TILE, 128]}),
    "linear_mtile_f32_m1024_k256_n64": ("linear_mtile_k256_n64", _linear_mtile_kn(256, 64),
                                        {"x": [M_TILE, 256], "w": [256, 64], "b": [M_TILE, 64]},
                                        {"y": [M_TILE, 64]}),
    "linear_mtile_f32_m1024_k256_n128_relu": ("linear_mtile_k256_n128_relu", _linear_mtile_kn_relu(256, 128),
                                              {"x": [M_TILE, 256], "w": [256, 128], "b": [M_TILE, 128]},
                                              {"y": [M_TILE, 128]}),
    "linear_mtile_f32_m1024_k256_n64_relu": ("linear_mtile_k256_n64_relu", _linear_mtile_kn_relu(256, 64),
                                             {"x": [M_TILE, 256], "w": [256, 64], "b": [M_TILE, 64]},
                                             {"y": [M_TILE, 64]}),
    "add_relu_f32_vec1024": ("add_relu", _add_relu,
                             {"a": [1, EVEC], "b": [1, EVEC]}, {"y": [1, EVEC]}),
    # Z4-3：batched MatMul 内核，一次处理最多 20 个 batch 的多头注意力矩阵乘
    "bmm_f32_20x64_k64_n64": ("bmm_20_k64_n64", _bmm_tile(20, 64, 64, 64),
                              {"x": [20, 64, 64], "w": [20, 64, 64]}, {"y": [20, 64, 64]}),
    "bmm_f32_20x64_k64_n128": ("bmm_20_k64_n128", _bmm_tile(20, 64, 64, 128),
                               {"x": [20, 64, 64], "w": [20, 64, 128]}, {"y": [20, 64, 128]}),
    "bmm_f32_20x64_k128_n64": ("bmm_20_k128_n64", _bmm_tile(20, 64, 128, 64),
                               {"x": [20, 64, 128], "w": [20, 128, 64]}, {"y": [20, 64, 64]}),
    # Z4-13：SDXL UNet attn stage 640 通道 / 10 头 / 256 token 的精确 batch=10 bmm
    "bmm_f32_10x256_k64_n256": ("bmm_10_k64_n256", _bmm_tile(10, 256, 64, 256),
                                 {"x": [10, 256, 64], "w": [10, 64, 256]}, {"y": [10, 256, 256]}),
    "bmm_f32_10x256_k256_n64": ("bmm_10_k256_n64", _bmm_tile(10, 256, 256, 64),
                                 {"x": [10, 256, 256], "w": [10, 256, 64]}, {"y": [10, 256, 64]}),
    "bmm_f32_10x256_k64_n128": ("bmm_10_k64_n128", _bmm_tile(10, 256, 64, 128),
                                 {"x": [10, 256, 64], "w": [10, 64, 128]}, {"y": [10, 256, 128]}),
    "bmm_f32_10x256_k128_n64": ("bmm_10_k128_n64", _bmm_tile(10, 256, 128, 64),
                                 {"x": [10, 256, 128], "w": [10, 128, 64]}, {"y": [10, 256, 64]}),
    # Z4-22：SDXL CLIP-L Text Encoder 12 头 × seq77 精确 batched MatMul
    # （QK^T: 77×64×77→N pad80；PV: 77×77×64→K pad80，M=96 实测最快）
    "bmm_f32_12x96_k64_n80": ("bmm_12x96_k64_n80", _bmm_tile(12, 96, 64, 80),
                               {"x": [12, 96, 64], "w": [12, 64, 80]}, {"y": [12, 96, 80]}),
    "bmm_f32_12x96_k80_n64": ("bmm_12x96_k80_n64", _bmm_tile(12, 96, 80, 64),
                               {"x": [12, 96, 80], "w": [12, 80, 64]}, {"y": [12, 96, 64]}),
    # Z4-24：SDXL CLIP-G（OpenCLIP bigG/14）20 头 × seq77 精确 batched MatMul
    "bmm_f32_20x96_k64_n80": ("bmm_20x96_k64_n80", _bmm_tile(20, 96, 64, 80),
                               {"x": [20, 96, 64], "w": [20, 64, 80]}, {"y": [20, 96, 80]}),
    "bmm_f32_20x96_k80_n64": ("bmm_20x96_k80_n64", _bmm_tile(20, 96, 80, 64),
                               {"x": [20, 96, 80], "w": [20, 80, 64]}, {"y": [20, 96, 64]}),
    # Z10-3：通用大 M/N batched tile（长 key 自注意力 QK 分块；任意 M/N 可继续分块或回退）
    "bmm_f32_20_m256_k64_n128": ("bmm_20_m256_k64_n128", _bmm_tile(20, 256, 64, 128),
                                  {"x": [20, 256, 64], "w": [20, 64, 128]}, {"y": [20, 256, 128]}),
    "bmm_f32_20_m512_k64_n256": ("bmm_20_m512_k64_n256", _bmm_tile(20, 512, 64, 256),
                                  {"x": [20, 512, 64], "w": [20, 64, 256]}, {"y": [20, 512, 256]}),
    "bmm_f32_20_m1024_k64_n256": ("bmm_20_m1024_k64_n256", _bmm_tile(20, 1024, 64, 256),
                                   {"x": [20, 1024, 64], "w": [20, 64, 256]}, {"y": [20, 1024, 256]}),
    "bmm_f32_10_m512_k64_n512": ("bmm_10_m512_k64_n512", _bmm_tile(10, 512, 64, 512),
                                  {"x": [10, 512, 64], "w": [10, 64, 512]}, {"y": [10, 512, 512]}),
    "bmm_f32_10_m1024_k64_n512": ("bmm_10_m1024_k64_n512", _bmm_tile(10, 1024, 64, 512),
                                   {"x": [10, 1024, 64], "w": [10, 64, 512]}, {"y": [10, 1024, 512]}),
    "quick_gelu_f32_vec65536": ("quick_gelu", _quick_gelu_kernel,
                                 {"x": [1, EVEC], "s": [1, EVEC]}, {"y": [1, EVEC]}),
    # Z4-13：多行融合 Softmax（256 列自注意力，77 列 cross-attn 用 80 列 padding）
    "softmax_rows_f32_w256": ("softmax_w256", _softmax_rows(256, 256),
                              {"x": [256, 256]}, {"y": [256, 256]}),
    "softmax_rows_f32_w77": ("softmax_w77", _softmax_rows(256, 80),
                             {"x": [256, 80]}, {"y": [256, 80]}),
    # Z4-14：融合标量缩放（运行期端口 s）的多行 Softmax 内核
    "softmax_scale_rows_f32_w256": ("softmax_scale_w256", _softmax_rows_scale(256, 256),
                                    {"x": [256, 256], "s": [1]}, {"y": [256, 256]}),
    "softmax_scale_rows_f32_w77": ("softmax_scale_w77", _softmax_rows_scale(256, 80),
                                   {"x": [256, 80], "s": [1]}, {"y": [256, 80]}),
    # Z4-23：CLIP-L 因果注意力 (scores * scale + causal_mask) -> Softmax 单内核
    "softmax_scale_mask_rows_f32_w77": ("softmax_scale_mask_w77", _softmax_rows_scale_mask(256, 80),
                                        {"x": [256, 80], "s": [1], "m": [256, 80]}, {"y": [256, 80]}),
    # Z4-24：CLIP-G 20 头 × 77 行 = 1540 行因果 Softmax 整批单次内核（CLIP-L 也可共用）
    "softmax_scale_mask_rows2560_f32_w77": ("softmax_scale_mask_w77_r2560",
                                            _softmax_rows_scale_mask(2560, 80),
                                            {"x": [2560, 80], "s": [1], "m": [2560, 80]},
                                            {"y": [2560, 80]}),
    # Z4-16：SDXL 10 头×256 行（2560 行）整批单次 Softmax 融合内核，省去 10 次 head 循环调用
    "softmax_scale_rows2560_f32_w256": ("softmax_scale_w256_r2560", _softmax_rows_scale(2560, 256),
                                        {"x": [2560, 256], "s": [1]}, {"y": [2560, 256]}),
    "softmax_scale_rows2560_f32_w77": ("softmax_scale_w77_r2560", _softmax_rows_scale(2560, 80),
                                       {"x": [2560, 80], "s": [1]}, {"y": [2560, 80]}),
    # Z4-21：SDXL VAE Encoder/Decoder mid-attention 8×8=64 token、宽度 64 的缩放 Softmax
    "softmax_scale_rows64_f32_w64": ("softmax_scale_w64", _softmax_rows_scale(64, 64),
                                     {"x": [64, 64], "s": [1]}, {"y": [64, 64]}),
    # Z4-28：SDXL VAE Decoder latent32→256 的 mid-attention 1024 token、宽度 1024 缩放 Softmax
    # （256 行分块，4 次调用替代原 68 次通用分解运算）
    "softmax_scale_rows256_f32_w1024": ("softmax_scale_w1024",
                                        _softmax_rows_scale(256, 1024),
                                        {"x": [256, 1024], "s": [1]},
                                        {"y": [256, 1024]}),
    # Z4-29：VAE decoder tile64（512px）mid-attention 4096 token、宽度 4096 缩放 Softmax
    # （256 行分块，4 次调用替代 1000+ 次通用分解运算）。
    "softmax_scale_rows256_f32_w4096": ("softmax_scale_w4096",
                                        _softmax_rows_scale(256, 4096),
                                        {"x": [256, 4096], "s": [1]},
                                        {"y": [256, 4096]}),
    # Z4-33：decoder tile96（9216 token）与 tile128（16384 token）mid-attention 缩放 Softmax
    "softmax_scale_rows256_f32_w9216": ("softmax_scale_w9216",
                                        _softmax_rows_scale(256, 9216),
                                        {"x": [256, 9216], "s": [1]},
                                        {"y": [256, 9216]}),
    "softmax_scale_rows256_f32_w16384": ("softmax_scale_w16384",
                                         _softmax_rows_scale(256, 16384),
                                         {"x": [256, 16384], "s": [1]},
                                         {"y": [256, 16384]}),
    "affine_wide_f32_vec1024": ("affine_wide", _affine_wide,
                                {"x": [1, EVEC], "scale": [1, EVEC], "bias": [1, EVEC]},
                                {"y": [1, EVEC]}),
    "affine_relu_f32_vec1024": ("affine_relu", _affine_relu,
                                {"x": [1, EVEC], "scale": [1, EVEC], "bias": [1, EVEC]},
                                {"y": [1, EVEC]}),
    "add_f32_vec64": ("add", _binary("Add"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "sub_f32_vec64": ("sub", _binary("Sub"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "sub_exp_f32_vec64": ("sub_exp", lambda gb: _sub_exp(gb),
                          {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "mul_f32_vec64": ("mul", _binary("Mul"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "div_f32_vec64": ("div", _binary("Div"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "relu_f32_vec64": ("relu", _unary("Relu"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "silu_f32_vec64": ("silu", _unary("Silu"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "gelu_tanh_f32_vec64": ("gelu_tanh", _gelu_tanh_kernel, {"x": [1, VEC]}, {"y": [1, VEC]}),
    "geglu_tanh_f32_vec64": ("geglu_tanh", _geglu_tanh_kernel,
                             {"val": [1, VEC], "gate": [1, VEC]}, {"y": [1, VEC]}),
    "geglu_exact_f32_vec64": ("geglu_exact", _geglu_exact_kernel,
                              {"val": [1, VEC], "gate": [1, VEC]}, {"y": [1, VEC]}),
    "sigmoid_f32_vec64": ("sigmoid", _unary("Sigmoid"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "tanh_f32_vec64": ("tanh", _unary("Tanh"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "exp_f32_vec64": ("exp", _unary("Exp"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "softmax_f32_vec64": ("softmax", _softmax, {"x": [1, VEC]}, {"y": [1, VEC]}),
    "layernorm_f32_vec64": ("layernorm", _layernorm,
                            {"x": [1, VEC], "scale": [VEC], "bias": [VEC]}, {"y": [1, VEC]}),
    "reduce_sum_f32_vec64": ("reduce_sum", _reduce_chunk("ReduceSum"),
                             {"x": [1, VEC]}, {"y": [1, 1]}),
    "reduce_max_f32_vec64": ("reduce_max", _reduce_chunk("ReduceMax"),
                             {"x": [1, VEC]}, {"y": [1, 1]}),
    "affine_f32_vec64": ("affine", _affine,
                         {"x": [1, VEC], "scale": [1, VEC], "bias": [1, VEC]},
                         {"y": [1, VEC]}),
    "reduce_min_f32_vec64": ("reduce_min", _reduce_chunk("ReduceMin"),
                             {"x": [1, VEC]}, {"y": [1, 1]}),
    "reduce_prod_f32_vec64": ("reduce_prod", _reduce_chunk("ReduceProd"),
                              {"x": [1, VEC]}, {"y": [1, 1]}),
    "reduce_sum_m1024_f32": ("reduce_sum_mrow", _reduce_mrow("ReduceSum"),
                             {"x": [M_TILE, VEC]}, {"y": [M_TILE, 1]}),
    "reduce_max_m1024_f32": ("reduce_max_mrow", _reduce_mrow("ReduceMax"),
                             {"x": [M_TILE, VEC]}, {"y": [M_TILE, 1]}),
    "reduce_min_m1024_f32": ("reduce_min_mrow", _reduce_mrow("ReduceMin"),
                             {"x": [M_TILE, VEC]}, {"y": [M_TILE, 1]}),
    "reduce_prod_m1024_f32": ("reduce_prod_mrow", _reduce_mrow("ReduceProd"),
                              {"x": [M_TILE, VEC]}, {"y": [M_TILE, 1]}),
    # 基础逐元素一元算子（任意元素数由 host 按 64 宽分块）
    "abs_f32_vec64": ("abs", _unary("Abs"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "neg_f32_vec64": ("neg", _unary("Neg"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "sqrt_f32_vec64": ("sqrt", _unary("Sqrt"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "log_f32_vec64": ("log", _unary("Log"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "erf_f32_vec64": ("erf", _unary("Erf"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "reciprocal_f32_vec64": ("reciprocal", _unary("Reciprocal"),
                             {"x": [1, VEC]}, {"y": [1, VEC]}),
    "ceil_f32_vec64": ("ceil", _unary("Ceil"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "floor_f32_vec64": ("floor", _unary("Floor"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "round_f32_vec64": ("round", _unary("Round"), {"x": [1, VEC]}, {"y": [1, VEC]}),
    "softsign_f32_vec64": ("softsign", _unary("Softsign"),
                           {"x": [1, VEC]}, {"y": [1, VEC]}),
    "hardswish_f32_vec64": ("hardswish", _unary("HardSwish"),
                            {"x": [1, VEC]}, {"y": [1, VEC]}),
    "hardsigmoid_f32_vec64": ("hardsigmoid",
                              _unary("HardSigmoid", alpha=1.0 / 6.0, beta=0.5),
                              {"x": [1, VEC]}, {"y": [1, VEC]}),
    "elu_f32_vec64": ("elu", _unary("Elu", alpha=1.0),
                      {"x": [1, VEC]}, {"y": [1, VEC]}),
    "selu_f32_vec64": ("selu",
                       _unary("Selu", alpha=1.6732632423543772, gamma=1.0507009873554805),
                       {"x": [1, VEC]}, {"y": [1, VEC]}),
    "leakyrelu_f32_vec64": ("leakyrelu", _unary("LeakyRelu", alpha=0.01),
                            {"x": [1, VEC]}, {"y": [1, VEC]}),
    # 基础逐元素二元算子
    "max_f32_vec64": ("max", _binary("Max"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "min_f32_vec64": ("min", _binary("Min"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "pow_f32_vec64": ("pow", _binary("Pow"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
    "mod_f32_vec64": ("mod", _binary("Mod"), {"a": [1, VEC], "b": [1, VEC]}, {"y": [1, VEC]}),
}


for _lw in LAYERNORM_WIDTHS:
    KERNELS[f"layernorm_rows_w{_lw}_f32"] = (
        f"layernorm_w{_lw}", _layernorm_rows(_lw),
        {"x": [LAYERNORM_ROW_TILE, _lw], "scale": [_lw], "bias": [_lw]},
        {"y": [LAYERNORM_ROW_TILE, _lw]},
    )

# Z4-16：SDXL attn stage 宽 640 的 256 行整批 LayerNorm 单次内核（原 128 行 tile 需 2 次调用）
KERNELS["layernorm_rows256_w640_f32"] = (
    "layernorm_w640_r256", _layernorm_rows(640, 256),
    {"x": [256, 640], "scale": [640], "bias": [640]},
    {"y": [256, 640]},
)

# Z41-2：SDXL 1080 热路径子块超级内核档位（按通道宽 640/1280 注册；其余宽度回退普通链）。
_LN_GEMM_TILES = [
    (1024, 640, 640),
    (512, 1280, 1280),
    # Z43：c1280 半行拆分并发档（NPU 1024 行 + GPU 剩余行）。
    (1024, 1280, 1280),
    # Z42：c1280 行数 2040 时单次完成（探针 9.33ms vs 4×m512 约12.3ms）。
    (2048, 1280, 1280),
]
for _m, _k, _n in _LN_GEMM_TILES:
    _kind = f"layernorm_gemm_m{_m}_k{_k}_n{_n}"
    KERNELS[f"layernorm_gemm_f32_m{_m}_k{_k}_n{_n}"] = (
        _kind, _layernorm_gemm_kernel(_m, _k, _n),
        {"x": [_m, _k], "ln_s": [_k], "ln_b": [_k], "w": [_k, _n], "b": [_m, _n]},
        {"y": [_m, _n]},
    )

_LN_QKV_TILES = [
    (1024, 640, 640),
    (512, 1280, 1280),
    # Z43：c1280 半行拆分并发档（NPU 1024 行 + GPU 剩余行）。
    (1024, 1280, 1280),
]
for _m, _k, _n in _LN_QKV_TILES:
    _kind = f"layernorm_qkv_m{_m}_k{_k}_n{_n}"
    KERNELS[f"layernorm_qkv_f32_m{_m}_k{_k}_n{_n}"] = (
        _kind, _layernorm_qkv_kernel(_m, _k, _n),
        {"x": [_m, _k], "ln_s": [_k], "ln_b": [_k],
         "wq": [_k, _n], "wk": [_k, _n], "wv": [_k, _n],
         "bq": [_m, _n], "bk": [_m, _n], "bv": [_m, _n]},
        {"yq": [_m, _n], "yk": [_m, _n], "yv": [_m, _n]},
    )

# c1280 FFN 大 tile (m=512) 在 3720 编译/执行出现 NaN，保留实测正确的 m=256 档；
# c640 同时保留 m=1024 与 m=512 两档供运行期按行数/代价选择。
_LN_FFN_TILES = [
    (1024, 640, 2560),
    (512, 640, 2560),
    (256, 1280, 5120),
]
for _m, _c, _h in _LN_FFN_TILES:
    _kind = f"layernorm_ffn_m{_m}_c{_c}_h{_h}"
    KERNELS[f"layernorm_ffn_f32_m{_m}_c{_c}_h{_h}"] = (
        _kind, _layernorm_ffn_kernel(_m, _c, _h),
        {"x": [_m, _c], "ln_s": [_c], "ln_b": [_c],
         "wv": [_c, _h], "wg": [_c, _h], "wd": [_h, _c],
         "bv": [_m, _h], "bg": [_m, _h], "bd": [_m, _c]},
        {"y": [_m, _c]},
    )


# Z41-3b：单 MatMul + Slice 的 FFN 超核档位（覆盖 c640/c1280 大 tile）。
_LN_FFN2_TILES = [
    (512, 640, 2560),
    (1024, 640, 2560),
    (256, 1280, 5120),
    (512, 1280, 5120),
    (1024, 1280, 5120),
]
for _m, _c, _h in _LN_FFN2_TILES:
    _kind = f"layernorm_ffn2_m{_m}_c{_c}_h{_h}"
    KERNELS[f"layernorm_ffn2_f32_m{_m}_c{_c}_h{_h}"] = (
        _kind, _layernorm_ffn2_kernel(_m, _c, _h),
        {"x": [_m, _c], "ln_s": [_c], "ln_b": [_c],
         "w_p": [_c, 2 * _h], "b_p": [_m, 2 * _h],
         "w_d": [_h, _c], "b_d": [_m, _c]},
        {"y": [_m, _c]},
    )

# Z41-19：更大 M 档位（仅 FFN2，无 residual 变体）。1080×1920 的 c1280 层
# 共 2040 行：旧 m1024 档要跑 2 次，m2048 档补 8 行零后一次完成，实测
# 快约 17% 且输出逐位一致；小行数仍由代价模型选择 m1024/m512 档。
_EXTRA_LN_FFN2_TILES = [
    (2048, 1280, 5120),
    # Z42：c640 行数 8160 时由 8×m1024 降至 4×m2048（实测单档快约 17%）。
    (2048, 640, 2560),
]
for _m, _c, _h in _EXTRA_LN_FFN2_TILES:
    _kind = f"layernorm_ffn2_m{_m}_c{_c}_h{_h}"
    KERNELS[f"layernorm_ffn2_f32_m{_m}_c{_c}_h{_h}"] = (
        _kind, _layernorm_ffn2_kernel(_m, _c, _h),
        {"x": [_m, _c], "ln_s": [_c], "ln_b": [_c],
         "w_p": [_c, 2 * _h], "b_p": [_m, 2 * _h],
         "w_d": [_h, _c], "b_d": [_m, _c]},
        {"y": [_m, _c]},
    )


# Z41-3：Flash-style 融合注意力 tile 档位（SDXL c640 10 头 / c1280 20 头，head_dim=64）。
_FLASH_ATTN_TILES = [
    (10, 512, 1024, 64),
    (20, 512, 1024, 64),
]
for _b, _mq, _nk, _d in _FLASH_ATTN_TILES:
    _kind = f"flash_attn_b{_b}_m{_mq}_n{_nk}_d{_d}"
    KERNELS[f"flash_attn_f32_b{_b}_m{_mq}_n{_nk}_d{_d}"] = (
        _kind, _flash_attn_kernel(_b, _mq, _nk, _d),
        {"q": [_b, _mq, _d], "kt": [_b, _d, _nk], "v": [_b, _nk, _d],
         "mask": [1, 1, _nk]},
        {"o": [_b, _mq, _d], "mx": [_b, _mq, 1], "l": [_b, _mq, 1]},
    )


# Z41-6：Softmax 原语融合注意力（MatMul -> Add(mask) -> Softmax -> MatMul）。
# 单 key tile 完整覆盖序列（n <= nk）时一次内核得到归一化输出，不需要 online
# merge；任意更长序列仍回退上面的 online Flash 分解内核。tile 尺寸与 head 数
# 均来自通用算子库，不枚举分辨率桶；运行期按 n 选最小可覆盖档。
def _flash_attn_sm_kernel(b, mq, nk, d=64, with_l=False):
    # Z41-18（with_l=True）：无 mask Add 的变体。Q/K 各多带 1 维：Q 尾维填
    # -BIG，K 真实行尾维填 0、补零行尾维填 1，于是真实 key 的 score 不变、
    # 补零 key 的 score 为 -BIG（等价于原 mask Add 的 -1e30，但不在整张
    # score 矩阵上做 Add）。V 仍为 d 维，输出直接是归一化结果，无宿主校正。
    dk = d + 1 if with_l else d
    def build(gb):
        # Z41-7：Q/K/V 直接接收 token-major `(1, len, b, d)` 连续布局，
        # 图内 Transpose 由 VCL 融合进 MatMul 访问；输出同样回 token-major，
        # 使 host 侧逐 query tile 拷贝与写回均为整块连续内存，省掉转置搬运。
        gb.add_input("q", (b, mq, dk), "float32")
        gb.add_input("k", (1, nk, b, dk), "float32")
        gb.add_input("v", (1, nk, b, d), "float32")
        if not with_l:
            gb.add_input("mask", (1, 1, 1, nk), "float32")
        gb.set_shape("kt_hm", (1, b, dk, nk), "float32")
        gb.add_op("Transpose", ["k"], ["kt_hm"], perm=(0, 2, 3, 1))
        gb.set_shape("v_hm", (1, b, nk, d), "float32")
        gb.add_op("Transpose", ["v"], ["v_hm"], perm=(0, 2, 1, 3))
        gb.set_shape("k3", (b, dk, nk), "float32")
        gb.add_op("Reshape", ["kt_hm"], ["k3"])
        gb.set_shape("v3", (b, nk, d), "float32")
        gb.add_op("Reshape", ["v_hm"], ["v3"])
        gb.set_shape("s", (b, mq, nk), "float32")
        gb.add_op("MatMul", ["q", "k3"], ["s"])
        if with_l:
            gb.set_shape("p", (b, mq, nk), "float32")
            gb.add_op("Softmax", ["s"], ["p"], axis=2)
        else:
            gb.set_shape("mask3", (1, 1, nk), "float32")
            gb.add_op("Reshape", ["mask"], ["mask3"])
            gb.set_shape("sm", (b, mq, nk), "float32")
            gb.add_op("Add", ["s", "mask3"], ["sm"])
            gb.set_shape("p", (b, mq, nk), "float32")
            gb.add_op("Softmax", ["sm"], ["p"], axis=2)
        gb.set_shape("o3", (b, mq, d), "float32")
        gb.add_op("MatMul", ["p", "v3"], ["o3"])
        gb.set_shape("o_hm", (1, b, mq, d), "float32")
        gb.add_op("Reshape", ["o3"], ["o_hm"])
        gb.set_shape("o", (1, mq, b, d), "float32")
        gb.add_op("Transpose", ["o_hm"], ["o"], perm=(0, 2, 1, 3))
        gb.add_output("o", (1, mq, b, d), "float32")
    return build


_FLASH_ATTN_SM_TILES = [
    # c640 self-attn（10 头，1080P tok=8160 -> nk8192；mq512 避免大 score 编译挂起）
    (10, 512, 8192, 64),
    # c640/c1280 cross-attn（ctx=77 -> nk80，避免补齐到128的37.5%无效计算）
    (10, 1024, 80, 64),
    (20, 1024, 80, 64),
    # c640/c1280 cross-attn（ctx=77 -> nk128；保留给更长 context 作最近档）
    (10, 1024, 128, 64),
    # c1280 self-attn（20 头，1080P tok=2040 -> nk2048；mq1024 吞吐 309 GFLOPS）
    (20, 1024, 2048, 64),
    (20, 1024, 128, 64),
]
for _b, _mq, _nk, _d in _FLASH_ATTN_SM_TILES:
    _kind = f"flash_attn_sm_b{_b}_m{_mq}_n{_nk}_d{_d}"
    KERNELS[f"flash_attn_sm_f32_b{_b}_m{_mq}_n{_nk}_d{_d}"] = (
        _kind, _flash_attn_sm_kernel(_b, _mq, _nk, _d),
        {"q": [_b, _mq, _d], "k": [1, _nk, _b, _d], "v": [1, _nk, _b, _d],
         "mask": [1, 1, 1, _nk]},
        {"o": [1, _mq, _b, _d]},
    )

# Z41-18：无 mask Add 的 Softmax 注意力大 tile 变体（用 Q/K 额外 1 维承载
# 补零 key 的 -BIG 掩码；探针实测单核较原带 mask 内核约省 30%+）。
# 只用于大 key tile（自注意力）与 nk=80 cross-attn；cross-attn 的 128 档
# 补齐比例较大仍保留带 mask 内核。任意 n 仍按 nk 档补齐 K/V 尾部零。
_FLASH_ATTN_SML_TILES = [
    (10, 512, 8192, 64),
    (20, 1024, 2048, 64),
    # Z41-21：b20 2040 token 一次 query tile 覆盖（mq2048 vs 两片 mq1024
    # 同计算行数但单核吞吐更高，探针 32.97 ms vs 2×18.31 ms）。
    (20, 2048, 2048, 64),
    (10, 1024, 80, 64),
    (20, 1024, 80, 64),
]
for _b, _mq, _nk, _d in _FLASH_ATTN_SML_TILES:
    _kind = f"flash_attn_sml_b{_b}_m{_mq}_n{_nk}_d{_d}"
    KERNELS[f"flash_attn_sml_f32_b{_b}_m{_mq}_n{_nk}_d{_d}"] = (
        _kind, _flash_attn_sm_kernel(_b, _mq, _nk, _d, with_l=True),
        {"q": [_b, _mq, _d + 1], "k": [1, _nk, _b, _d + 1],
         "v": [1, _nk, _b, _d]},
        {"o": [1, _mq, _b, _d]},
    )


for _gn in GROUPNORM_SHAPES:
    _n, _c, _h, _w, _g, _e = _gn
    _gk = _groupnorm_kind(*_gn)
    _gshapes = ({"x": [_n, _c, _h, _w], "scale": [_c], "bias": [_c]},
                {"y": [_n, _c, _h, _w]})
    KERNELS[f"{_gk}_f32"] = (_gk, _groupnorm_kernel(*_gn), *_gshapes)
    # Z4-9：GN 紧接 SiLU 的单内核融合（GroupNormalization -> Silu）
    _gsk = _gk.replace("groupnorm_", "groupnorm_silu_", 1)
    KERNELS[f"{_gsk}_f32"] = (
        _gsk, _groupnorm_kernel(*_gn, silu=True), *_gshapes)


# Z3-3：多 M/K/N tile 档位（小空间尺寸用小 M 内核、大矩阵用大 K/N 内核）。
# 全部为无 ReLU 版（线性后接 ReLU 时由运行时在输出上补一次宽向量 relu）；
# m1024 k256 历史档仍保留其 _relu 融合版。
_EXTRA_LINEAR_TILES = [
    # (M, K, N)
    # Z4-5：M=64 的更大 K/N tile（SDXL 1280/5120/11520 维投影与 conv im2col）
    (64, 1280, 256), (64, 1280, 512), (64, 2048, 512), (64, 1024, 512),
    (64, 256, 64), (64, 256, 128), (64, 256, 256),
    (64, 512, 64), (64, 512, 128), (64, 512, 256),
    (64, 1024, 128), (64, 1024, 256),
    (256, 256, 64), (256, 256, 128), (256, 256, 256),
    (256, 512, 64), (256, 512, 128), (256, 512, 256),
    (256, 1024, 128), (256, 1024, 256),
    # Z4-15：SDXL UNet 注意力投影实测高频 K=N=640（QKV/输出投影），
    # 精确 K=640/N=640 tile 免去 K 补到 1024 与 N 拆 3 块的浪费。
    (256, 640, 640),
    # Z4-18：SDXL 卷积 im2col 高频 N=320（内层卷积 3×3 的 K=Ci*9 为 960 整数倍），
    # 精确 K=960/N=320 tile 免去旧 N=256+64 拆块与 K 补零；K=256/N=320 覆盖 1×1 小输入卷积。
    (256, 960, 320), (256, 256, 320),
    # Z10-3：通用大 K 窄 N tile（长 key PV 的 ex@V，N=头维 64；任意 K 仍可继续分 K 块）
    (1024, 2048, 64), (1024, 4096, 64),
    # Z10-3：通用大 K/N 投影 tile（640/1280/5120 宽投影减少 K/N 分块；任意 M/K/N 仍可分块）
    (1024, 1024, 512), (1024, 1024, 640), (1024, 640, 640),
    # Z4-19：SDXL VAE Decoder 高频通道/空间档（512/256/128 通道，K=1152/2304/4608=Ci*9，
    # M=64/256/1024/4096）：精确大 K/N tile 减少 K 补零与拆块，小 M 档覆盖首尾 1×1 卷积。
    (256, 2304, 512),
    (64, 2304, 512), (64, 64, 512),
    (2048, 1152, 128), (2048, 1152, 256), (2048, 1152, 64),
    (1024, 2304, 256), (1024, 2304, 512),
    (1024, 512, 64), (1024, 512, 128), (1024, 512, 256),
    # Z4-38：通用 attention 大 N tile（N=512 一次覆盖整头宽，减少半宽双发）
    (1024, 512, 512),
    (2048, 256, 64), (2048, 256, 128),
    (2048, 512, 64), (2048, 512, 128),
    # Z4-21：真实 SDXL VAE Encoder/Decoder 精确通道×空间档：
    # 覆盖 conv_in K=27、下采样 128/256/512 通道、1×1 shortcut、小 N conv_out。
    (4096, 32, 128),
    (4096, 1152, 128), (4096, 1152, 16),
    (1024, 1152, 256), (1024, 1152, 128),
    (256, 2304, 256), (256, 256, 512),
    (1024, 128, 256),
    (64, 4608, 16), (64, 512, 512),
    # Z4-22：真实 SDXL CLIP-L Text Encoder 精确 token 档（seq=77 用 M=128 内核，
    # 微基准 M=128 比 M=77/80/96 更快；hidden=768，MLP 768→3072→768 单次大 N/K tile）
    (128, 768, 768), (128, 768, 3072), (128, 3072, 768),
    # Z4-24：真实 SDXL CLIP-G（OpenCLIP bigG/14，hidden=1280，MLP 5120）精确 M=128 档
    (128, 1280, 1280), (128, 1280, 3840), (128, 1280, 5120), (128, 5120, 1280),
    # Z4-24：CLIP-G seq=77 的 out_proj 与 c_proj 用 M=80 更贴合 77 行，实测较 M=128 快
    (80, 1280, 1280), (80, 5120, 1280),
]
for _m, _kt, _nt in _EXTRA_LINEAR_TILES:
    _base_kind = (f"linear_mtile_k{_kt}_n{_nt}" if _m == M_TILE
                  else f"linear_mtile_m{_m}_k{_kt}_n{_nt}")
    _shapes = ({"x": [_m, _kt], "w": [_kt, _nt], "b": [_m, _nt]}, {"y": [_m, _nt]})
    _key_base = f"linear_mtile_f32_m{_m}_k{_kt}_n{_nt}"
    KERNELS[_key_base] = (_base_kind, _linear_tile(_m, _kt, _nt, relu=False), *_shapes)
    KERNELS[_key_base + "_relu"] = (
        _base_kind + "_relu", _linear_tile(_m, _kt, _nt, relu=True), *_shapes)

# Z3-3：更宽的多行归约内核（M=4096/16384）：大池化一次归约上万行，减少命令数。
for _rm in (4096, 16384):
    for _opname, _opcls in (("sum", "ReduceSum"), ("max", "ReduceMax"),
                            ("min", "ReduceMin"), ("prod", "ReduceProd")):
        _rkind = f"reduce_{_opname}_mrow_m{_rm}"
        KERNELS[f"reduce_{_opname}_m{_rm}_f32"] = (
            _rkind, _reduce_mrow(_opcls, _rm),
            {"x": [_rm, VEC]}, {"y": [_rm, 1]},
        )

# 逐元素一元/二元内核统一用 EVEC=65536 宽（_unary/_binary 构造器），
# 其余归约/归一化/线性仍按各自固定 tile。
_NON_ELEM_KINDS = {"linear", "linear_mtile", "linear_mtile_k256_n128", "linear_mtile_k256_n64",
                   "linear_mtile_k256_n128_relu", "linear_mtile_k256_n64_relu", "add_relu",
                   "softmax", "layernorm", "affine", "affine_wide", "affine_relu",
                   "reduce_sum", "reduce_max", "reduce_min", "reduce_prod",
                   "reduce_sum_mrow", "reduce_max_mrow", "reduce_min_mrow", "reduce_prod_mrow"}
for _key, (_kind, _fn, _ins, _outs) in list(KERNELS.items()):
    if (_kind in _NON_ELEM_KINDS or _kind.startswith("linear")
            or _kind.startswith("bmm") or _kind.startswith("layernorm_")
            or _kind.startswith("flash_attn")
            or _kind.startswith("groupnorm_") or "_mrow" in _kind):
        continue
    _new_ins = {n: ([1, EVEC] if s == [1, VEC] else s) for n, s in _ins.items()}
    _new_outs = {n: ([1, EVEC] if s == [1, VEC] else s) for n, s in _outs.items()}
    KERNELS[_key] = (_kind, _fn, _new_ins, _new_outs)


# Z4-34/35：宽向量逐元素内核（1M 元素/次，即 4MiB/端口），用于任意尺寸
# 通用算子链（GroupNorm/LayerNorm/Softmax 分解、逐元素运算）。原 65536 宽度
# 内核保留供小张量和现有测试；宽版由运行期按 kind+"_w1m" 自动优先选择，
# 把 31x47 整图解码中 18469 次小块内核调用降到约 1/16，1080P 等大图同理。
WIDE_EVEC = 1048576
_WIDE_BINARY_OPS = [
    ("add", "Add"), ("sub", "Sub"), ("mul", "Mul"), ("div", "Div"),
    ("max", "Max"), ("min", "Min"), ("pow", "Pow"), ("mod", "Mod"),
]
_WIDE_UNARY_OPS = [
    ("relu", "Relu", {}), ("silu", "Silu", {}), ("sigmoid", "Sigmoid", {}),
    ("tanh", "Tanh", {}), ("exp", "Exp", {}), ("abs", "Abs", {}),
    ("neg", "Neg", {}), ("sqrt", "Sqrt", {}), ("log", "Log", {}),
    ("erf", "Erf", {}), ("reciprocal", "Reciprocal", {}),
    ("ceil", "Ceil", {}), ("floor", "Floor", {}), ("round", "Round", {}),
    ("softsign", "Softsign", {}), ("hardswish", "HardSwish", {}),
    ("hardsigmoid", "HardSigmoid", {"alpha": 1.0 / 6.0, "beta": 0.5}),
    ("elu", "Elu", {"alpha": 1.0}),
    ("selu", "Selu", {"alpha": 1.6732632423543772, "gamma": 1.0507009873554805}),
    ("leakyrelu", "LeakyRelu", {"alpha": 0.01}),
]
_wsh1 = {"a": [1, WIDE_EVEC], "b": [1, WIDE_EVEC]}
_wsh1o = {"y": [1, WIDE_EVEC]}
for _wname, _wop in _WIDE_BINARY_OPS:
    KERNELS[f"{_wname}_f32_w1m"] = (
        f"{_wname}_w1m", _binary(_wop, evec=WIDE_EVEC), _wsh1, _wsh1o)
KERNELS["sub_exp_f32_w1m"] = (
    "sub_exp_w1m", (lambda gb: _sub_exp(gb, evec=WIDE_EVEC)), _wsh1, _wsh1o)
for _wname, _wop, _wattrs in _WIDE_UNARY_OPS:
    KERNELS[f"{_wname}_f32_w1m"] = (
        f"{_wname}_w1m", _unary(_wop, evec=WIDE_EVEC, **_wattrs),
        {"x": [1, WIDE_EVEC]}, _wsh1o)
_w3sh = {"x": [1, WIDE_EVEC], "scale": [1, WIDE_EVEC], "bias": [1, WIDE_EVEC]}
for _wname, _wfn, _wbase in (
        ("affine_wide", _affine_wide, "affine_wide"),
        ("affine_relu", _affine_relu, "affine_relu")):
    KERNELS[f"{_wname}_f32_w1m"] = (
        f"{_wbase}_w1m", (lambda gb, _f=_wfn: _f(gb, evec=WIDE_EVEC)),
        _w3sh, _wsh1o)
KERNELS["affine_silu_f32_vec64"] = (
    "affine_silu", lambda gb: _affine_silu(gb),
    {"x": [1, EVEC], "scale": [1, EVEC], "bias": [1, EVEC]}, {"y": [1, EVEC]})
KERNELS["affine_silu_f32_w1m"] = (
    "affine_silu_w1m", lambda gb: _affine_silu(gb, evec=WIDE_EVEC),
    _w3sh, _wsh1o)
KERNELS["quick_gelu_f32_w1m"] = (
    "quick_gelu_w1m", (lambda gb: _quick_gelu_kernel(gb, evec=WIDE_EVEC)),
    {"x": [1, WIDE_EVEC], "s": [1, WIDE_EVEC]}, _wsh1o)
KERNELS["gelu_tanh_f32_w1m"] = (
    "gelu_tanh_w1m", (lambda gb: _gelu_tanh_kernel(gb, evec=WIDE_EVEC)),
    {"x": [1, WIDE_EVEC]}, _wsh1o)
KERNELS["geglu_tanh_f32_w1m"] = (
    "geglu_tanh_w1m", (lambda gb: _geglu_tanh_kernel(gb, evec=WIDE_EVEC)),
    {"val": [1, WIDE_EVEC], "gate": [1, WIDE_EVEC]}, _wsh1o)
KERNELS["geglu_exact_f32_w1m"] = (
    "geglu_exact_w1m", (lambda gb: _geglu_exact_kernel(gb, evec=WIDE_EVEC)),
    {"val": [1, WIDE_EVEC], "gate": [1, WIDE_EVEC]}, _wsh1o)
KERNELS["add_relu_f32_w1m"] = (
    "add_relu_w1m", (lambda gb: _add_relu(gb, evec=WIDE_EVEC)),
    _wsh1, _wsh1o)


# Z4-35：4M 宽向量逐元素/归约档（16MiB/端口），给 900x900/1080P 等大空间
# 通用算子链进一步减少 Python/命令提交次数；中等张量仍走 1M 档。
WIDE4_EVEC = 4194304
_w4sh = {"a": [1, WIDE4_EVEC], "b": [1, WIDE4_EVEC]}
_w4sho = {"y": [1, WIDE4_EVEC]}
for _wname, _wop in _WIDE_BINARY_OPS:
    KERNELS[f"{_wname}_f32_w4m"] = (
        f"{_wname}_w4m", _binary(_wop, evec=WIDE4_EVEC), _w4sh, _w4sho)
KERNELS["sub_exp_f32_w4m"] = (
    "sub_exp_w4m", (lambda gb: _sub_exp(gb, evec=WIDE4_EVEC)), _w4sh, _w4sho)
for _wname, _wop, _wattrs in _WIDE_UNARY_OPS:
    KERNELS[f"{_wname}_f32_w4m"] = (
        f"{_wname}_w4m", _unary(_wop, evec=WIDE4_EVEC, **_wattrs),
        {"x": [1, WIDE4_EVEC]}, _w4sho)
_w43sh = {"x": [1, WIDE4_EVEC], "scale": [1, WIDE4_EVEC], "bias": [1, WIDE4_EVEC]}
for _wname, _wfn, _wbase in (
        ("affine_wide", _affine_wide, "affine_wide"),
        ("affine_relu", _affine_relu, "affine_relu"),
        ("affine_silu", _affine_silu, "affine_silu")):
    KERNELS[f"{_wname}_f32_w4m"] = (
        f"{_wbase}_w4m", (lambda gb, _f=_wfn: _f(gb, evec=WIDE4_EVEC)),
        _w43sh, _w4sho)
# Z32：标量 scale/bias 的温和宽度档（128K/256K/512K/1M/2M/4M），给
# GroupNorm 折入仿射后的逐通道大空间张量按空间尺寸选档、免广播搬运。
_scalar_aff_sh = {"x": [1, EVEC], "scale": [1], "bias": [1]}
_scalar_aff_sho = {"y": [1, EVEC]}
KERNELS["affine_silu_scalar_f32"] = (
    "affine_silu_scalar", lambda gb: _affine_silu_scalar(gb),
    _scalar_aff_sh, _scalar_aff_sho)
for _swidth, _ssuffix in ((131072, "w128k"), (262144, "w256k"),
                          (524288, "w512k"), (WIDE_EVEC, "w1m"),
                          (2097152, "w2m"), (WIDE4_EVEC, "w4m")):
    KERNELS[f"affine_silu_scalar_f32_{_ssuffix}"] = (
        f"affine_silu_scalar_{_ssuffix}",
        (lambda gb, _w=_swidth: _affine_silu_scalar(gb, evec=_w)),
        {"x": [1, _swidth], "scale": [1], "bias": [1]},
        {"y": [1, _swidth]})
KERNELS["quick_gelu_f32_w4m"] = (
    "quick_gelu_w4m", (lambda gb: _quick_gelu_kernel(gb, evec=WIDE4_EVEC)),
    {"x": [1, WIDE4_EVEC], "s": [1, WIDE4_EVEC]}, _w4sho)
KERNELS["gelu_tanh_f32_w4m"] = (
    "gelu_tanh_w4m", (lambda gb: _gelu_tanh_kernel(gb, evec=WIDE4_EVEC)),
    {"x": [1, WIDE4_EVEC]}, _w4sho)
KERNELS["geglu_tanh_f32_w4m"] = (
    "geglu_tanh_w4m", (lambda gb: _geglu_tanh_kernel(gb, evec=WIDE4_EVEC)),
    {"val": [1, WIDE4_EVEC], "gate": [1, WIDE4_EVEC]}, _w4sho)
KERNELS["geglu_exact_f32_w4m"] = (
    "geglu_exact_w4m", (lambda gb: _geglu_exact_kernel(gb, evec=WIDE4_EVEC)),
    {"val": [1, WIDE4_EVEC], "gate": [1, WIDE4_EVEC]}, _w4sho)
KERNELS["add_relu_f32_w4m"] = (
    "add_relu_w4m", (lambda gb: _add_relu(gb, evec=WIDE4_EVEC)),
    _w4sh, _w4sho)
# 4M 宽多行归约：65536 行 × 64 宽，一次处理 4M 元素（31x47 整图 GroupNorm
# 的大张量归约由 12 次 m16384 降为 3 次）。
KERNELS["reduce_sum_m65536_f32"] = (
    "reduce_sum_mrow_m65536", _reduce_mrow("ReduceSum", 65536),
    {"x": [65536, VEC]}, {"y": [65536, 1]},
)


# Z4-36：通用 GroupNorm 融合统计内核。输入按 (行块 × 64 宽) 排布，每行块带
# 所属 group 的 2^k 归一化系数 scale 与均值 mean（运行期端口）：
#   gn_sum:   y = sum(x * scale)                      （分组求和）
#   gn_stats: y = sum((x * scale - mean)^2)           （融合缩放+去均值+平方+求和）
# 原先需要 scale mul / sub / sq mul / reduce 四趟全张量读写，现在只读 x 一趟
# （另加一次分组求和），且 final affine 可直接作用在原始 x 上（mean 折进 bias）。
def _gn_sum_mrow(m):
    def build(gb):
        gb.add_input("x", (m, VEC), "float32")
        gb.add_input("scale", (m, 1), "float32")
        gb.set_shape("xs", (m, VEC), "float32")
        gb.add_op("Mul", ["x", "scale"], ["xs"])
        gb.set_shape("y", (m, 1), "float32")
        gb.add_op("ReduceSum", ["xs"], ["y"], axes=[1], keepdims=1)
        gb.add_output("y", (m, 1), "float32")
    return build


def _gn_stats_mrow(m):
    def build(gb):
        gb.add_input("x", (m, VEC), "float32")
        gb.add_input("scale", (m, 1), "float32")
        gb.add_input("mean", (m, 1), "float32")
        gb.set_shape("xs", (m, VEC), "float32")
        gb.add_op("Mul", ["x", "scale"], ["xs"])
        gb.set_shape("d", (m, VEC), "float32")
        gb.add_op("Sub", ["xs", "mean"], ["d"])
        gb.set_shape("sq", (m, VEC), "float32")
        gb.add_op("Mul", ["d", "d"], ["sq"])
        gb.set_shape("y", (m, 1), "float32")
        gb.add_op("ReduceSum", ["sq"], ["y"], axes=[1], keepdims=1)
        gb.add_output("y", (m, 1), "float32")
    return build


for _gm in (16384, 65536):
    _gsh = {"x": [_gm, VEC], "scale": [_gm, 1]}
    _gsho = {"y": [_gm, 1]}
    KERNELS[f"gn_sum_m{_gm}_f32"] = (
        f"gn_sum_mrow_m{_gm}", _gn_sum_mrow(_gm), _gsh, _gsho)
    KERNELS[f"gn_stats_m{_gm}_f32"] = (
        f"gn_stats_mrow_m{_gm}", _gn_stats_mrow(_gm),
        {"x": [_gm, VEC], "scale": [_gm, 1], "mean": [_gm, 1]}, _gsho)


# Z4-26：常见 Conv2D 形状的原生 NPU 内核（x/w/b 全为运行期端口，任意权重零重编）。
# 只覆盖常见 SDXL VAE 桶；未命中的任意卷积形状仍由运行时零编译 im2col+linear 组合执行。
# 每个条目为 (x_shape, w_shape, strides, pads, residual_flags)：bias 端口始终存在，
# residual_flags 为 True 的变体内核额外带 r 端口并在内核内融合 Add。
_CONV2D_SPECS = [
    ((1, 3, 256, 256), (128, 3, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 4, 32, 32), (4, 4, 1, 1), (1, 1), (0, 0, 0, 0), (False,)),
    ((1, 4, 32, 32), (512, 4, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 8, 32, 32), (8, 8, 1, 1), (1, 1), (0, 0, 0, 0), (False,)),
    ((1, 128, 128, 128), (256, 128, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 128, 128, 128), (256, 128, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 128, 256, 256), (3, 128, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 128, 256, 256), (128, 128, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 128, 257, 257), (128, 128, 3, 3), (2, 2), (0, 0, 0, 0), (False,)),
    ((1, 256, 64, 64), (512, 256, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 256, 64, 64), (512, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 256, 128, 128), (256, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 256, 129, 129), (256, 256, 3, 3), (2, 2), (0, 0, 0, 0), (False,)),
    ((1, 256, 256, 256), (128, 256, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 256, 256, 256), (128, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 256, 256, 256), (256, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 512, 32, 32), (8, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 512, 32, 32), (512, 512, 1, 1), (1, 1), (0, 0, 0, 0), (False, True)),
    ((1, 512, 32, 32), (512, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 512, 64, 64), (512, 512, 1, 1), (1, 1), (0, 0, 0, 0), (False, True)),
    ((1, 512, 64, 64), (512, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 512, 65, 65), (512, 512, 3, 3), (2, 2), (0, 0, 0, 0), (False,)),
    ((1, 512, 128, 128), (256, 512, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 512, 128, 128), (256, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 512, 128, 128), (512, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    # Z4-29：VAE decoder tile64（latent 64→像素 512）桶；与 Z4-26/28 相同的
    # x/w/b[/r] 运行期端口约定，未命中形状仍回退通用零编译路径。
    ((1, 4, 64, 64), (4, 4, 1, 1), (1, 1), (0, 0, 0, 0), (False,)),
    ((1, 4, 64, 64), (512, 4, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 512, 256, 256), (512, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 512, 256, 256), (256, 512, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 512, 256, 256), (256, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 256, 512, 512), (256, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 256, 512, 512), (128, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 256, 512, 512), (128, 256, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 128, 512, 512), (128, 128, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 128, 512, 512), (3, 128, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    # Z4-33：VAE decoder tile96（latent 96→像素 768）与 tile128（latent 128→像素 1024）
    # 原生 Conv2D 桶。每一档按真实 SDXL VAE decoder 四个空间阶段生成：
    # S→2S→4S→8S；未命中的形状仍回退通用零编译路径。
    ((1, 4, 96, 96), (4, 4, 1, 1), (1, 1), (0, 0, 0, 0), (False,)),
    ((1, 4, 96, 96), (512, 4, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 512, 96, 96), (512, 512, 1, 1), (1, 1), (0, 0, 0, 0), (False, True)),
    ((1, 512, 96, 96), (512, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 512, 192, 192), (512, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 512, 384, 384), (512, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 512, 384, 384), (256, 512, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 512, 384, 384), (256, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 256, 384, 384), (256, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 256, 768, 768), (256, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 256, 768, 768), (128, 256, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 256, 768, 768), (128, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 128, 768, 768), (128, 128, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 128, 768, 768), (3, 128, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 4, 128, 128), (4, 4, 1, 1), (1, 1), (0, 0, 0, 0), (False,)),
    ((1, 4, 128, 128), (512, 4, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 512, 128, 128), (512, 512, 1, 1), (1, 1), (0, 0, 0, 0), (False, True)),
    ((1, 512, 256, 256), (512, 512, 3, 3), (1, 1), (1, 1, 1, 1), (True,)),
    ((1, 512, 512, 512), (512, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 512, 512, 512), (256, 512, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 512, 512, 512), (256, 512, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 256, 512, 512), (256, 256, 3, 3), (1, 1), (1, 1, 1, 1), (True,)),
    ((1, 256, 1024, 1024), (256, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 256, 1024, 1024), (128, 256, 1, 1), (1, 1), (0, 0, 0, 0), (True,)),
    ((1, 256, 1024, 1024), (128, 256, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
    ((1, 128, 1024, 1024), (128, 128, 3, 3), (1, 1), (1, 1, 1, 1), (False, True)),
    ((1, 128, 1024, 1024), (3, 128, 3, 3), (1, 1), (1, 1, 1, 1), (False,)),
]
KERNEL_CONV_META = {}


def _conv2d_fixed_kernel(xs, ws, ys, strides, pads, residual=False,
                         dtype="float32"):
    def build(gb):
        _, _, kh, kw = ws
        gb.add_input("x", tuple(xs), dtype)
        gb.add_input("w", tuple(ws), dtype)
        gb.add_input("b", (1, ws[0], 1, 1), dtype)
        if residual:
            gb.add_input("r", tuple(ys), dtype)
        gb.set_shape("c", tuple(ys), dtype)
        gb.add_op(
            "Conv", ["x", "w"], ["c"],
            strides=[int(strides[0]), int(strides[1])],
            pads=[int(v) for v in pads],
            dilations=[1, 1], group=1,
            kernel_shape=[int(kh), int(kw)], auto_pad="NOTSET",
        )
        if residual:
            gb.set_shape("a", tuple(ys), dtype)
            gb.add_op("Add", ["c", "b"], ["a"])
            gb.set_shape("y", tuple(ys), dtype)
            gb.add_op("Add", ["a", "r"], ["y"])
        else:
            gb.set_shape("y", tuple(ys), dtype)
            gb.add_op("Add", ["c", "b"], ["y"])
        gb.add_output("y", tuple(ys), dtype)
    return build


for _xs, _ws, _st, _pads, _flags in _CONV2D_SPECS:
    _n, _c, _h, _w = _xs
    _o, _cg, _kh, _kw = _ws
    _oh = (_h + _pads[0] + _pads[2] - _kh) // _st[0] + 1
    _ow = (_w + _pads[1] + _pads[3] - _kw) // _st[1] + 1
    _ys = [_n, _o, _oh, _ow]
    _pdesc = f"{_pads[0]}" if len(set(_pads)) == 1 else "".join(str(v) for v in _pads)
    _kshape = f"k{_kh}x{_kw}"
    _sshape = f"s{_st[0]}x{_st[1]}"
    for _res in _flags:
        _kind = f"conv2d_n{_n}_c{_c}_h{_h}_w{_w}_o{_o}_{_kshape}_{_sshape}_p{_pdesc}"
        if _res:
            _kind += "_res"
        _key = "conv2d_f32_" + _kind[len("conv2d_"):]
        _ins = {"x": list(_xs), "w": list(_ws), "b": [1, _o, 1, 1]}
        if _res:
            _ins["r"] = list(_ys)
        KERNELS[_key] = (
            _kind, _conv2d_fixed_kernel(_xs, _ws, _ys, _st, _pads, residual=_res),
            _ins, {"y": list(_ys)},
        )
        KERNEL_CONV_META[_key] = {
            "conv": {
                "x": list(_xs), "w": list(_ws), "y": list(_ys),
                "strides": list(_st), "pads": list(_pads), "residual": bool(_res),
            }
        }


# Z41-6：UNet 通用 3×3/1×1 原生 Conv f16 空间 tile 档（S=64，任意 H/W 分块）
# 与 f32 VAE 桶并存；x/w/b 全为运行期 f16 端口。实测 c320/c640/c1280 分别
# 1.37/1.63/2.09 TFLOPS，替代 host im2col + f32 linear（约 50–80× 提速）。
_CONV2D_F16_PAIRS = [
    # 3×3 same-padding（conv_in/out、resblock in/out、transition、upsample conv）
    (4, 320), (320, 4), (320, 320), (320, 640), (640, 640), (640, 320),
    (640, 1280), (1280, 1280), (960, 320), (960, 640), (1280, 640),
    (1920, 640), (1920, 1280), (2560, 1280),
    # 1×1 skip_connection 投影
    (320, 640), (640, 320), (640, 1280), (960, 320), (960, 640),
    (1280, 640), (1920, 640), (1920, 1280), (2560, 1280),
]
# Z42：除 S=64 外补通用空间 tile S=36（p=1 有效区 34×34）与 S=72（70×70）。
# 任意 H/W 仍由运行时按标定耗时模型分块，不含任何分辨率白名单；S=36 适合
# 34×60 低分辨率高通道特征图，S=72 对 68×120/136×240 可显著减少边界 tile。
_CONV2D_F16_SIZES = (64, 36, 72)
_CONV2D_F16_S = 64
for _S in _CONV2D_F16_SIZES:
    for _c, _o in _CONV2D_F16_PAIRS:
        for _kh, _kw, _pad in ((3, 3, 1), (1, 1, 0)):
            if _kh == 1 and (_c == 4 or _c == _o):
                continue
            _xs = (1, _c, _S, _S)
            _ws = (_o, _c, _kh, _kw)
            _ys = (1, _o, _S, _S)
            _kind = (f"conv2d_f16_n1_c{_c}_h{_S}_w{_S}_o{_o}_"
                     f"k{_kh}x{_kw}_s1x1_p{_pad}")
            _key = _kind
            KERNELS[_key] = (
                _kind, _conv2d_fixed_kernel(_xs, _ws, _ys, (1, 1), (_pad,) * 4,
                                            residual=False, dtype="float16"),
                {"x": list(_xs), "w": list(_ws), "b": [1, _o, 1, 1]},
                {"y": list(_ys)},
            )
            KERNEL_CONV_META[_key] = {
                "conv": {
                    "x": list(_xs), "w": list(_ws), "y": list(_ys),
                    "strides": [1, 1], "pads": [_pad] * 4, "residual": False,
                }
            }


# Z4-28：GroupNorm -> SiLU -> Conv2D [-> residual Add] 单内核融合桶。
# 仅覆盖 SDXL VAE Encoder/Decoder 实际出现的 GN+SiLU→3×3 Conv 形状；
# x/scale/bias/w/cb[/r] 均为运行期端口，任意权重零重编。未命中的架构
# 继续按 GN+SiLU + Conv 两步或通用零编译路径执行。
_GN_SILU_CONV_PAIRS = frozenset({
    ((1, 128, 128, 128), (256, 128, 3, 3)),
    ((1, 128, 256, 256), (3, 128, 3, 3)),
    ((1, 128, 256, 256), (128, 128, 3, 3)),
    ((1, 128, 512, 512), (3, 128, 3, 3)),
    ((1, 128, 512, 512), (128, 128, 3, 3)),
    ((1, 256, 64, 64), (512, 256, 3, 3)),
    ((1, 256, 128, 128), (256, 256, 3, 3)),
    ((1, 256, 256, 256), (128, 256, 3, 3)),
    ((1, 256, 256, 256), (256, 256, 3, 3)),
    ((1, 256, 512, 512), (128, 256, 3, 3)),
    ((1, 512, 32, 32), (8, 512, 3, 3)),
    ((1, 512, 32, 32), (512, 512, 3, 3)),
    ((1, 512, 64, 64), (512, 512, 3, 3)),
    ((1, 512, 128, 128), (256, 512, 3, 3)),
    ((1, 512, 128, 128), (512, 512, 3, 3)),
    ((1, 512, 256, 256), (256, 512, 3, 3)),
    # Z4-33：tile96 / tile128 decoder 的 GN->SiLU->Conv 融合对
    ((1, 512, 96, 96), (512, 512, 3, 3)),
    ((1, 512, 192, 192), (512, 512, 3, 3)),
    ((1, 512, 384, 384), (512, 512, 3, 3)),
    ((1, 512, 384, 384), (256, 512, 3, 3)),
    ((1, 256, 384, 384), (256, 256, 3, 3)),
    ((1, 256, 768, 768), (256, 256, 3, 3)),
    ((1, 256, 768, 768), (128, 256, 3, 3)),
    ((1, 128, 768, 768), (128, 128, 3, 3)),
    ((1, 128, 768, 768), (3, 128, 3, 3)),
    ((1, 512, 256, 256), (512, 512, 3, 3)),
    ((1, 512, 512, 512), (512, 512, 3, 3)),
    ((1, 512, 512, 512), (256, 512, 3, 3)),
    ((1, 256, 512, 512), (256, 256, 3, 3)),
    ((1, 256, 1024, 1024), (256, 256, 3, 3)),
    ((1, 256, 1024, 1024), (128, 256, 3, 3)),
    ((1, 128, 1024, 1024), (128, 128, 3, 3)),
    ((1, 128, 1024, 1024), (3, 128, 3, 3)),
})
_GN_SILU_CONV_GROUPS = 32
_GN_SILU_CONV_EPS = 1e-6
KERNEL_GN_CONV_META = {}


def _gn_silu_conv2d_fixed_kernel(xs, ws, ys, strides, pads, groups, eps,
                                 residual=False):
    def build(gb):
        n, c, h, w = xs
        o, _, kh, kw = ws
        gb.add_input("x", tuple(xs), "float32")
        gb.add_input("scale", (c,), "float32")
        gb.add_input("bias", (c,), "float32")
        gb.add_input("w", tuple(ws), "float32")
        gb.add_input("cb", (1, o, 1, 1), "float32")
        if residual:
            gb.add_input("r", tuple(ys), "float32")
        gb.set_shape("g", tuple(xs), "float32")
        gb.add_op("GroupNormalization", ["x", "scale", "bias"], ["g"],
                  num_groups=int(groups), epsilon=float(eps))
        gb.set_shape("s", tuple(xs), "float32")
        gb.add_op("Silu", ["g"], ["s"])
        gb.set_shape("cv", tuple(ys), "float32")
        gb.add_op(
            "Conv", ["s", "w"], ["cv"],
            strides=[int(strides[0]), int(strides[1])],
            pads=[int(v) for v in pads],
            dilations=[1, 1], group=1,
            kernel_shape=[int(kh), int(kw)], auto_pad="NOTSET",
        )
        if residual:
            gb.set_shape("a", tuple(ys), "float32")
            gb.add_op("Add", ["cv", "cb"], ["a"])
            gb.set_shape("y", tuple(ys), "float32")
            gb.add_op("Add", ["a", "r"], ["y"])
        else:
            gb.set_shape("y", tuple(ys), "float32")
            gb.add_op("Add", ["cv", "cb"], ["y"])
        gb.add_output("y", tuple(ys), "float32")
    return build


for _xs, _ws, _st, _pads, _flags in _CONV2D_SPECS:
    if (_xs, _ws) not in _GN_SILU_CONV_PAIRS:
        continue
    _n, _c, _h, _w = _xs
    _o, _cg, _kh, _kw = _ws
    _oh = (_h + _pads[0] + _pads[2] - _kh) // _st[0] + 1
    _ow = (_w + _pads[1] + _pads[3] - _kw) // _st[1] + 1
    _ys = [_n, _o, _oh, _ow]
    for _res in _flags:
        _kind = (f"gn_silu_conv2d_n{_n}_c{_c}_h{_h}_w{_w}_o{_o}"
                 f"_g{_GN_SILU_CONV_GROUPS}_e{_gn_eps_tag(_GN_SILU_CONV_EPS)}"
                 f"_k{_kh}x{_kw}_s{_st[0]}x{_st[1]}"
                 f"_p{_pads[0] if len(set(_pads)) == 1 else ''.join(str(v) for v in _pads)}")
        if _res:
            _kind += "_res"
        _key = "gn_silu_conv2d_f32_" + _kind[len("gn_silu_conv2d_"):]
        _ins = {
            "x": list(_xs), "scale": [_c], "bias": [_c],
            "w": list(_ws), "cb": [1, _o, 1, 1],
        }
        if _res:
            _ins["r"] = list(_ys)
        KERNELS[_key] = (
            _kind,
            _gn_silu_conv2d_fixed_kernel(
                _xs, _ws, _ys, _st, _pads,
                _GN_SILU_CONV_GROUPS, _GN_SILU_CONV_EPS, residual=bool(_res)),
            _ins, {"y": list(_ys)},
        )
        KERNEL_GN_CONV_META[_key] = {
            "gn_conv": {
                "x": list(_xs), "w": list(_ws), "y": list(_ys),
                "strides": list(_st), "pads": list(_pads),
                "residual": bool(_res),
                "groups": _GN_SILU_CONV_GROUPS,
                "eps": _GN_SILU_CONV_EPS,
            }
        }


# Z38：affine+SiLU 融合进 tiled Conv。只编译 VAE 1080 热路径实际使用的通用
# tile 形状（S<=128），端口 x/scale/bias/w/b[/r] 全运行期输入、任何权重零重编；
# 未命中形状由运行时回退普通 GN 分解 + affine + tiled Conv。
_AFFINE_SILU_CONV_META = {}
_AFFINE_SILU_CONV_HOT = {
    ((1, 512, 32, 32), (512, 512, 1, 1), (0, 0, 0, 0)),
    ((1, 512, 64, 64), (512, 512, 1, 1), (0, 0, 0, 0)),
    ((1, 512, 64, 64), (512, 512, 3, 3), (1, 1, 1, 1)),
    ((1, 512, 128, 128), (256, 512, 1, 1), (0, 0, 0, 0)),
    ((1, 512, 128, 128), (256, 512, 3, 3), (1, 1, 1, 1)),
    ((1, 256, 128, 128), (256, 256, 3, 3), (1, 1, 1, 1)),
    ((1, 256, 256, 256), (128, 256, 1, 1), (0, 0, 0, 0)),
    ((1, 256, 256, 256), (128, 256, 3, 3), (1, 1, 1, 1)),
}


def _affine_silu_conv2d_fixed_kernel(xs, ws, ys, strides, pads, residual=False,
                                     dtype="float32"):
    def build(gb):
        n, c, h, w = xs
        kh, kw = ws[2], ws[3]
        gb.add_input("x", tuple(xs), dtype)
        gb.add_input("scale", (1, c, 1, 1), dtype)
        gb.add_input("bias", (1, c, 1, 1), dtype)
        gb.add_input("w", tuple(ws), dtype)
        gb.add_input("b", (1, ws[0], 1, 1), dtype)
        if residual:
            gb.add_input("r", tuple(ys), dtype)
        gb.set_shape("m", tuple(xs), dtype)
        gb.add_op("Mul", ["x", "scale"], ["m"])
        gb.set_shape("a0", tuple(xs), dtype)
        gb.add_op("Add", ["m", "bias"], ["a0"])
        gb.set_shape("s", tuple(xs), dtype)
        gb.add_op("Silu", ["a0"], ["s"])
        gb.set_shape("c", tuple(ys), dtype)
        gb.add_op(
            "Conv", ["s", "w"], ["c"],
            strides=[int(strides[0]), int(strides[1])],
            pads=[int(v) for v in pads],
            dilations=[1, 1], group=1,
            kernel_shape=[int(kh), int(kw)], auto_pad="NOTSET",
        )
        if residual:
            gb.set_shape("a", tuple(ys), dtype)
            gb.add_op("Add", ["c", "b"], ["a"])
            gb.set_shape("y", tuple(ys), dtype)
            gb.add_op("Add", ["a", "r"], ["y"])
        else:
            gb.set_shape("y", tuple(ys), dtype)
            gb.add_op("Add", ["c", "b"], ["y"])
        gb.add_output("y", tuple(ys), dtype)
    return build


for _xs, _ws, _st, _pads, _flags in _CONV2D_SPECS:
    if (_xs, _ws, tuple(_pads)) not in _AFFINE_SILU_CONV_HOT:
        continue
    if tuple(_st) != (1, 1) or len(set(_pads)) != 1:
        continue
    _n, _c, _h, _w = _xs
    _o, _cg, _kh, _kw = _ws
    _oh = (_h + _pads[0] + _pads[2] - _kh) // _st[0] + 1
    _ow = (_w + _pads[1] + _pads[3] - _kw) // _st[1] + 1
    _ys = [_n, _o, _oh, _ow]
    _pdesc = f"{_pads[0]}"
    for _res in _flags:
        _kind = (f"affine_silu_conv2d_n{_n}_c{_c}_h{_h}_w{_w}_o{_o}_"
                 f"k{_kh}x{_kw}_s1x1_p{_pdesc}")
        if _res:
            _kind += "_res"
        _key = "affine_conv2d_f32_" + _kind[len("affine_silu_conv2d_"):]
        _ins = {"x": list(_xs), "scale": [1, _c, 1, 1],
                "bias": [1, _c, 1, 1], "w": list(_ws),
                "b": [1, _o, 1, 1]}
        if _res:
            _ins["r"] = list(_ys)
        KERNELS[_key] = (
            _kind,
            _affine_silu_conv2d_fixed_kernel(_xs, _ws, _ys, _st, _pads,
                                             residual=_res),
            _ins, {"y": list(_ys)},
        )
        _AFFINE_SILU_CONV_META[_key] = {
            "affine_conv": {
                "x": list(_xs), "w": list(_ws), "y": list(_ys),
                "strides": list(_st), "pads": list(_pads),
                "residual": bool(_res),
            }
        }


# Z41-5：f16 线性/超级内核孪生档位。与 f32 共用同一份 IR 构造器，仅编译
# dtype=float16；运行时按 dtype 自动选择（普通 f16 线性 1.6–2.05×，超核
# 1.55–2.03× 实测吞吐提升）。不改变 f32 内核与调用方口径。
_F16_TWIN_KEYS = [
    "layernorm_gemm_f32_m1024_k640_n640",
    "layernorm_gemm_f32_m512_k1280_n1280",
    "layernorm_qkv_f32_m1024_k640_n640",
    "layernorm_qkv_f32_m512_k1280_n1280",
    "layernorm_ffn2_f32_m512_c640_h2560",
    "layernorm_ffn2_f32_m1024_c640_h2560",
    "layernorm_ffn2_f32_m256_c1280_h5120",
    "layernorm_ffn2_f32_m512_c1280_h5120",
    "layernorm_ffn2_f32_m1024_c1280_h5120",
    "layernorm_ffn2_f32_m2048_c1280_h5120",
    "layernorm_ffn2_f32_m2048_c640_h2560",
    "layernorm_gemm_f32_m2048_k1280_n1280",
    "layernorm_gemm_f32_m1024_k1280_n1280",
    "layernorm_qkv_f32_m1024_k1280_n1280",
    "linear_mtile_f32_m1024_k640_n640",
    "linear_mtile_f32_m256_k640_n640",
    "linear_mtile_f32_m1024_k1024_n640",
    "linear_mtile_f32_m1024_k1024_n512",
]
KERNEL_DTYPES = {}
for _k in _F16_TWIN_KEYS:
    _kind, _fn, _ins, _outs = KERNELS[_k]
    _k16 = _k.replace("_f32_", "_f16_")
    _ins16 = dict(_ins)
    if _k.startswith("layernorm_gemm_"):
        _m, _kdim = _ins16["x"]; _n = _ins16["w"][1]
        _fn16 = _layernorm_gemm_kernel(_m, _kdim, _n, bias_vec=True)
        _ins16["b"] = [1, _n]
    elif _k.startswith("layernorm_qkv_"):
        _m, _kdim = _ins16["x"]; _n = _ins16["wq"][1]
        _fn16 = _layernorm_qkv_kernel(_m, _kdim, _n, bias_vec=True)
        for _tag in ("q", "k", "v"):
            _ins16[f"b{_tag}"] = [1, _n]
    elif _k.startswith("layernorm_ffn2_"):
        _m, _c = _ins16["x"]; _h = _ins16["w_p"][1] // 2
        _fn16 = _layernorm_ffn2_kernel(_m, _c, _h, bias_vec=True)
        _ins16["b_p"] = [1, 2 * _h]
        _ins16["b_d"] = [1, _c]
    elif _k.startswith("linear_mtile_"):
        _m, _kt = _ins16["x"]; _nt = _ins16["w"][1]
        _fn16 = _linear_tile(_m, _kt, _nt, relu=False, bias_vec=True)
        _ins16["b"] = [1, _nt]
    else:
        _fn16 = _fn
    KERNELS[_k16] = (_kind + "_f16", _fn16, _ins16, _outs)
    KERNEL_DTYPES[_k16] = "float16"

# Z42：QKV 合并单 GEMM f16 档位（LN -> MatMul(k,3n) + bias）。
# 仅覆盖已实测有净收益的通用行 tile：c1280 m2048（21.5ms vs 4×m512 38.9ms）、
# c640 m1024（3.57ms vs 4.27ms）；其他形状/行数由运行时按行数自动回退旧 QKV 内核。
_LN_QKV_CAT_TILES = [
    (2048, 1280, 1280),
    (1024, 640, 640),
]
for _m, _kdim, _n in _LN_QKV_CAT_TILES:
    _key = f"layernorm_qkvcat_f16_m{_m}_k{_kdim}_n{_n}"
    KERNELS[_key] = (
        f"layernorm_qkvcat_m{_m}_k{_kdim}_n{_n}_f16",
        _layernorm_qkv_cat_kernel(_m, _kdim, _n),
        {"x": [_m, _kdim], "ln_s": [_kdim], "ln_b": [_kdim],
         "w": [_kdim, 3 * _n], "b": [1, 3 * _n]},
        {"y": [_m, 3 * _n]},
    )
    KERNEL_DTYPES[_key] = "float16"

# Z41-20：b10 长序列（nk=8192）无 mask 注意力 f16 大 query tile。
# 1080×1920 的 c640 顶层自注意力 seq=8160：f32 mq=512 需 16 个 tile，
# f16 mq=1024 只需 8 个；探针单 tile 39.87 ms，整层约 319 ms vs 398 ms。
_FLASH_ATTN_SML_F16_TILES = [
    (10, 1024, 8192, 64),
    (20, 2048, 2048, 64),
    # Z43：mid 自注意力 query 行拆分（NPU m1024 + iGPU 其余行并发）。
    (20, 1024, 2048, 64),
    (10, 1024, 80, 64),
    (20, 1024, 80, 64),
    # Z42：cross-attention nk=80 大 query tile，整段2040/8160行调用数减半。
    (10, 2048, 80, 64),
    (20, 2048, 80, 64),
]
for _b, _mq, _nk, _d in _FLASH_ATTN_SML_F16_TILES:
    _kind = f"flash_attn_sml_b{_b}_m{_mq}_n{_nk}_d{_d}_f16"
    _key = f"flash_attn_sml_f16_b{_b}_m{_mq}_n{_nk}_d{_d}"
    KERNELS[_key] = (
        _kind, _flash_attn_sm_kernel(_b, _mq, _nk, _d, with_l=True),
        {"q": [_b, _mq, _d + 1], "k": [1, _nk, _b, _d + 1],
         "v": [1, _nk, _b, _d]},
        {"o": [1, _mq, _b, _d]},
    )
    KERNEL_DTYPES[_key] = "float16"

# Z41-14：FFN2 f16 超核的残差融合变体（输入多一个 f16 残差 r，输出已含残差
# Add）。通用行 tile 档位覆盖全部 f16 FFN2 形状，未命中仍走独立 Add。
_LN_FFN2_RES_KEYS = []
for _m, _c, _h in _LN_FFN2_TILES:
    _kr = f"layernorm_ffn2_f16_res_m{_m}_c{_c}_h{_h}"
    KERNELS[_kr] = (
        f"layernorm_ffn2_m{_m}_c{_c}_h{_h}_f16_res",
        _layernorm_ffn2_kernel(_m, _c, _h, residual=True, bias_vec=True),
        {"x": [_m, _c], "ln_s": [_c], "ln_b": [_c],
         "w_p": [_c, 2 * _h], "b_p": [1, 2 * _h],
         "w_d": [_h, _c], "b_d": [1, _c], "r": [_m, _c]},
        {"y": [_m, _c]},
    )
    KERNEL_DTYPES[_kr] = "float16"
    _LN_FFN2_RES_KEYS.append(_kr)
for _k in [k for k in KERNELS if k.startswith("conv2d_f16_")]:
    KERNEL_DTYPES[_k] = "float16"

# Z41-14：f16 GN 折叠仿射+SiLU+3×3 卷积融合档。复用通用 S=64 空间 tile 与
# UNet 全部 Conv 通道对，x/scale/bias/w/b 全为运行期 f16 端口（任意权重零重编）。
# 作用是把 GroupNorm 统计之后的整张 affine+SiLU 全张量读写并进 Conv，省掉
# `_wide_affine` 全张量内核与 host 广播填充；未命中通道对自动回退通用路径。
_AFFINE_SILU_CONV_F16_PAIRS = sorted(set(_CONV2D_F16_PAIRS))
for _S in _CONV2D_F16_SIZES:
    for _c, _o in _AFFINE_SILU_CONV_F16_PAIRS:
        _xs = (1, _c, _S, _S)
        _ws = (_o, _c, 3, 3)
        _ys = (1, _o, _S, _S)
        _kind = (f"affine_silu_conv2d_f16_n1_c{_c}_h{_S}_w{_S}"
                 f"_o{_o}_k3x3_s1x1_p1")
        _key = _kind
        KERNELS[_key] = (
            _kind,
            _affine_silu_conv2d_fixed_kernel(
                _xs, _ws, _ys, (1, 1), (1, 1, 1, 1), residual=False,
                dtype="float16"),
            {"x": list(_xs), "scale": [1, _c, 1, 1], "bias": [1, _c, 1, 1],
             "w": list(_ws), "b": [1, _o, 1, 1]},
            {"y": list(_ys)},
        )
        KERNEL_DTYPES[_key] = "float16"
        _AFFINE_SILU_CONV_META[_key] = {
            "affine_conv": {
                "x": list(_xs), "w": list(_ws), "y": list(_ys),
                "strides": [1, 1], "pads": [1, 1, 1, 1], "residual": False,
            }
        }

# 额外精确 f16 线性档位：FF proj K=640/N=512（5120 整除 512）与 FF down
# K=2560/N=640（单 K tile 避免多 K 链；f32 多 K 路径保持原样）。
for _m, _kt, _nt, _kkey, _kname in (
    (1024, 640, 512, "linear_mtile_f16_m1024_k640_n512",
     "linear_mtile_k640_n512_f16"),
    (1024, 1280, 640, "linear_mtile_f16_m1024_k1280_n640",
     "linear_mtile_k1280_n640_f16"),
    (1024, 2560, 640, "linear_mtile_f16_m1024_k2560_n640",
     "linear_mtile_k2560_n640_f16"),
    # Z41-11：更大 M=2048 档，减少同一权重块的 M tile 调用次数（任意 M
    # 仍按 tail 补零通用处理，不绑定分辨率）。
    (2048, 640, 640, "linear_mtile_f16_m2048_k640_n640",
     "linear_mtile_m2048_k640_n640_f16"),
    (2048, 1280, 640, "linear_mtile_f16_m2048_k1280_n640",
     "linear_mtile_m2048_k1280_n640_f16"),
    (2048, 2560, 640, "linear_mtile_f16_m2048_k2560_n640",
     "linear_mtile_m2048_k2560_n640_f16"),
    # Z41-24：小 M f16 档。cross-attn 的 K/V 投影输入只有 ctx=77 行，
    # 之前复用 M=1024/K=2560 tile 造成 ~13 倍无效计算；任意 M<=80 的行数
    # 都可通用命中该档（M>80 仍按 ceil(M/80) 分块或由代价模型选大 tile），
    # K=2048 为 SDXL 文本上下文的常见隐藏维（其他 K 自动补零回退）。
    (80, 2048, 640, "linear_mtile_f16_m80_k2048_n640",
     "linear_mtile_m80_k2048_n640_f16"),
    (80, 2048, 1280, "linear_mtile_f16_m80_k2048_n1280",
     "linear_mtile_m80_k2048_n1280_f16"),
):
    KERNELS[_kkey] = (
        _kname, _linear_tile(_m, _kt, _nt, relu=False, bias_vec=True),
        {"x": [_m, _kt], "w": [_kt, _nt], "b": [1, _nt]},
        {"y": [_m, _nt]},
    )
    KERNEL_DTYPES[_kkey] = "float16"


def build_kernel(key: str, spec, backend: NpuBackend, dtype: str = "float32"):
    kind, fn, in_shapes, out_shapes = spec
    dtype = KERNEL_DTYPES.get(key, dtype)
    gb = GraphBuilder(f"npux_kernel_{key}")
    for name, shape in in_shapes.items():
        gb.add_input(name, tuple(shape), dtype)
    fn(gb)
    g = gb.build()
    t0 = time.perf_counter()
    blob, meta, ports = backend.compile_blob(g, shapes=g.shapes, dtype=dtype)
    rec = {
        "kind": kind,
        "blob": blob,
        "inputs": in_shapes,
        "outputs": out_shapes,
        "port_in": list(ports[0]),
        "port_out": list(ports[1]),
        "blob_bytes": len(blob),
        "nodes": meta.get("nodes"),
        "dtype": dtype,
        "compile_seconds": round(time.perf_counter() - t0, 3),
        "meta": meta,
    }
    if key in KERNEL_CONV_META:
        rec.update(KERNEL_CONV_META[key])
    if key in KERNEL_GN_CONV_META:
        rec.update(KERNEL_GN_CONV_META[key])
    if key in _AFFINE_SILU_CONV_META:
        rec.update(_AFFINE_SILU_CONV_META[key])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts", "zero_kernels"))
    ap.add_argument("--platform", default=None, help="目标平台（缺省按本机）")
    ap.add_argument("--dtype", default="float32", choices=["float32"])
    ap.add_argument("--only", default=None, help="逗号分隔的 kernel key 子集")
    ap.add_argument("--merge", action="store_true",
                    help="与 --only 配合：把新内核合并进已有 manifest，保留其余内核")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    backend = NpuBackend()
    if args.platform:
        from npux import vcl
        backend._compiler = vcl.Compiler(target=args.platform)

    keys = list(KERNELS) if not args.only else [k.strip() for k in args.only.split(",") if k.strip()]
    manifest = {
        "format": 1,
        "name": "npux-zero-primitive-kernels",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dtype": args.dtype,
        "tile": {"vec": VEC, "k": K, "n": N, "m": M_TILE, "elem_vec": EVEC, "elem_wide_vec": WIDE_EVEC, "elem_4m_vec": WIDE4_EVEC},
        "target": getattr(getattr(backend.compiler, "target", None), "platform", None),
        "compiler_version": ".".join(str(x) for x in backend.compiler.info.version[:2]),
        "kernels": {},
    }
    if args.only and args.merge:
        mpath0 = os.path.join(args.out, "manifest.json")
        if os.path.isfile(mpath0):
            with open(mpath0, "r", encoding="utf-8") as fp:
                old = json.load(fp)
            manifest["kernels"] = dict(old.get("kernels") or {})
    t_all = time.perf_counter()
    for key in keys:
        spec = KERNELS[key]
        rec = build_kernel(key, spec, backend, args.dtype)
        fname = f"{key}.blob"
        path = os.path.join(args.out, fname)
        with open(path, "wb") as fp:
            fp.write(rec.pop("blob"))
        rec["file"] = fname
        rec["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        rec["meta"] = {k: v for k, v in rec["meta"].items()
                       if k in ("target", "device_id", "tiles", "dtype")}
        manifest["kernels"][key] = rec
        print(f"[kernel] {key}: {rec['blob_bytes']} B  compile={rec['compile_seconds']}s  "
              f"sha256={rec['sha256'][:12]}")
    manifest["build_seconds"] = round(time.perf_counter() - t_all, 3)
    if not args.only:
        # 全量重建时清掉已不在 KERNELS 中的旧 blob，避免目录残留过期产物
        keep = {f"{k}.blob" for k in keys}
        for fn in os.listdir(args.out):
            if fn.endswith(".blob") and fn not in keep:
                os.remove(os.path.join(args.out, fn))
    mpath = os.path.join(args.out, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=False, indent=2)
    print(f"manifest -> {mpath}  ({len(manifest['kernels'])} kernels, "
          f"{manifest['build_seconds']}s)")


if __name__ == "__main__":
    main()
