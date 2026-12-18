"""numpy 参考执行器。

存在的意义不是快，是「绝对正确」。所有 NPU/GPU 结果都要拿它对拍。
S1 会补齐算子到常用子集，覆盖率目标 ≥95%。
"""

import math
import os

import numpy as np

# Conv 占 CV 模型 90%+ 的耗时，纯 numpy 的 im2col 只有 ~22 GFLOPS。
# torch 已在环境里（走 oneDNN），给 Conv 加一条快路径；
# 设 NPUX_CPU_FAST=0 可退回纯 numpy，用于交叉验证。
_FAST = os.environ.get("NPUX_CPU_FAST", "1") != "0"
try:
    import torch as _torch
    import torch.nn.functional as _F

    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


def _bcast(a, b):
    return a.astype(np.float32, copy=False), b.astype(np.float32, copy=False)


OPS = {}


def op(name):
    def deco(fn):
        OPS[name] = fn
        return fn

    return deco


@op("MatMul")
def _matmul(node, v):
    a, b = v[node.inputs[0]], v[node.inputs[1]]
    # 多头注意力的 (1,12,128,64)@(1,12,64,128) 走 numpy 是逐 batch 循环，
    # torch 侧是批量 GEMM
    if _FAST and _HAS_TORCH and a.dtype == np.float32 and b.dtype == np.float32:
        try:
            return {node.outputs[0]: _n(_torch.matmul(_t(a), _t(b)))}
        except Exception:
            pass
    return {node.outputs[0]: np.matmul(a.astype(np.float32, copy=False),
                                       b.astype(np.float32, copy=False))}


@op("Gemm")
def _gemm(node, v):
    a, b = v[node.inputs[0]], v[node.inputs[1]]
    alpha = float(node.attrs.get("alpha", 1.0))
    beta = float(node.attrs.get("beta", 1.0))
    transA = int(node.attrs.get("transA", 0))
    transB = int(node.attrs.get("transB", 0))
    if transA:
        a = a.T
    if transB:
        b = b.T
    y = alpha * (a.astype(np.float32, copy=False) @ b.astype(np.float32, copy=False))
    if len(node.inputs) > 2 and node.inputs[2] in v:
        y = y + beta * v[node.inputs[2]].astype(np.float32, copy=False)
    return {node.outputs[0]: y}


def _qdq_broadcast_param(param, ndim, axis, dtype):
    """QDQ 参数按 axis 对齐到输入形状（支持 per-tensor 标量与 per-channel 向量）。"""
    a = np.asarray(param, dtype)
    if a.ndim == 1 and a.size > 1 and ndim >= 2:
        ax = int(axis) % ndim
        shape = [1] * ndim
        shape[ax] = a.size
        a = a.reshape(shape)
    return a


@op("DequantizeLinear")
def _dequantize_linear(node, v):
    xq = v[node.inputs[0]]
    scale = v[node.inputs[1]] if len(node.inputs) > 1 and node.inputs[1] in v else np.asarray(1.0, np.float32)
    zp = v[node.inputs[2]] if len(node.inputs) > 2 and node.inputs[2] in v else np.asarray(0, np.float32)
    axis = int((getattr(node, "attrs", None) or {}).get("axis", 1))
    ndim = np.asarray(xq).ndim
    sc = _qdq_broadcast_param(scale, ndim, axis, np.float32)
    z = _qdq_broadcast_param(zp, ndim, axis, np.float32)
    y = (np.asarray(xq, np.float32) - z) * sc
    return {node.outputs[0]: y.astype(np.float32)}


@op("QuantizeLinear")
def _quantize_linear(node, v):
    x = v[node.inputs[0]].astype(np.float32)
    scale = v[node.inputs[1]] if len(node.inputs) > 1 and node.inputs[1] in v else np.asarray(1.0, np.float32)
    zp = v[node.inputs[2]] if len(node.inputs) > 2 and node.inputs[2] in v else np.asarray(0, np.float32)
    axis = int((getattr(node, "attrs", None) or {}).get("axis", 1))
    sc = _qdq_broadcast_param(scale, x.ndim, axis, np.float32)
    z = _qdq_broadcast_param(zp, x.ndim, axis, np.float32)
    q = np.clip(np.round(x / sc) + z, -128, 127)
    return {node.outputs[0]: q.astype(np.int8)}


@op("Add")
def _add(node, v):
    a, b = _bcast(v[node.inputs[0]], v[node.inputs[1]])
    return {node.outputs[0]: a + b}


@op("Sub")
def _sub(node, v):
    a, b = _bcast(v[node.inputs[0]], v[node.inputs[1]])
    return {node.outputs[0]: a - b}


@op("Mul")
def _mul(node, v):
    a, b = _bcast(v[node.inputs[0]], v[node.inputs[1]])
    return {node.outputs[0]: a * b}


@op("Div")
def _div(node, v):
    a, b = _bcast(v[node.inputs[0]], v[node.inputs[1]])
    return {node.outputs[0]: a / b}


@op("Pow")
def _pow(node, v):
    a, b = _bcast(v[node.inputs[0]], v[node.inputs[1]])
    return {node.outputs[0]: np.power(a, b)}


@op("Relu")
def _relu(node, v):
    return {node.outputs[0]: np.maximum(v[node.inputs[0]].astype(np.float32, copy=False), 0.0)}


@op("Sigmoid")
def _sigmoid(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    return {node.outputs[0]: 1.0 / (1.0 + np.exp(-x))}


@op("Tanh")
def _tanh(node, v):
    return {node.outputs[0]: np.tanh(v[node.inputs[0]].astype(np.float32, copy=False))}


@op("Gelu")
def _gelu(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    return {node.outputs[0]: 0.5 * x * (1.0 + np.vectorize(math.erf)(x / np.sqrt(2.0)))}


def _t(x):
    """numpy -> torch，dtype 对齐；连续性不足时才复制。"""
    if x.dtype != np.float32:
        x = x.astype(np.float32, copy=False)
    if not x.flags["C_CONTIGUOUS"]:
        x = np.ascontiguousarray(x)
    return _torch.from_numpy(x)


def _n(t):
    return t.detach().numpy()


@op("Erf")
def _erf(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    # np.vectorize(math.erf) 是逐个标量过 Python 解释器，(128,3072) 要 43 ms
    if _FAST and _HAS_TORCH:
        try:
            return {node.outputs[0]: _n(_torch.erf(_t(x)))}
        except Exception:
            pass
    try:
        from scipy.special import erf as _sp_erf

        return {node.outputs[0]: _sp_erf(x).astype(np.float32, copy=False)}
    except Exception:
        return {node.outputs[0]: np.vectorize(math.erf)(x).astype(np.float32, copy=False)}


@op("Silu")
def _silu(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    return {node.outputs[0]: x / (1.0 + np.exp(-x))}


@op("Softmax")
def _softmax(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    axis = int(node.attrs.get("axis", -1))
    # 长序列注意力 (1,6,1500,1500)=13.5M 元素，numpy 要 max/sub/exp/sum/div 五次全量遍历
    if _FAST and _HAS_TORCH and x.dtype == np.float32:
        try:
            return {node.outputs[0]: _n(_torch.softmax(_t(x), dim=axis))}
        except Exception:
            pass
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return {node.outputs[0]: e / e.sum(axis=axis, keepdims=True)}


@op("Reshape")
def _reshape(node, v):
    x = v[node.inputs[0]]
    target = node.attrs.get("shape")
    if target is None:
        # Swin 导出的 shape 向量有时是 (N,1)/(1,N)，Reshape 语义按一维读
        target = np.asarray(v[node.inputs[1]]).astype(np.int64).ravel().tolist()
    target = [int(d) for d in target]
    if -1 in target:
        target[target.index(-1)] = x.size // int(np.prod([d for d in target if d > 0]))
    return {node.outputs[0]: x.reshape(target)}


@op("Transpose")
def _transpose(node, v):
    x = v[node.inputs[0]]
    perm = node.attrs.get("perm")
    return {node.outputs[0]: np.transpose(x, perm)}


@op("Concat")
def _concat(node, v):
    axis = int(node.attrs.get("axis", -1))
    xs = [v[n] for n in node.inputs]
    # 整数张量（shape/index 链）必须保 dtype，转 f32 会让 Reshape 的 pattern 变成浮点
    if any(x.dtype.kind != "f" for x in xs):
        return {node.outputs[0]: np.concatenate(xs, axis=axis)}
    return {node.outputs[0]: np.concatenate(
        [x.astype(np.float32, copy=False) for x in xs], axis=axis)}


_CAST_TO = {
    1: np.float32, 10: np.float16, 6: np.int32, 7: np.int64,
    2: np.uint8, 3: np.int8, 9: np.bool_,
}


@op("Cast")
def _cast(node, v):
    """IR 的 Cast 属性 `to` 是**整数枚举**（1=f32, 6=i32, 7=i64…），不是 dtype 名。

    此前只按 dtype 名查 DTYPES，`to=6` 一律落到默认 np.float32——折叠出来的
    「转 i32 的索引常量」实际是 f32，`_const` 又把它压成 f16，vpux 随后报
    "indices must be of int32 or int64 type. But instead got: f16"
    （X18 的 BERT padding 掩码链就是这么炸的）。
    """
    x = v[node.inputs[0]]
    to = node.attrs.get("to", 1)
    from ...ir import DTYPES

    if isinstance(to, (int, np.integer)):
        dtype = _CAST_TO.get(int(to), np.float32)
    else:
        dtype = DTYPES.get(str(to), np.float32)
    return {node.outputs[0]: x.astype(dtype)}


@op("ReduceMean")
def _reduce_mean(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    axes = node.attrs.get("axes")
    keep = bool(node.attrs.get("keepdims", 1))
    return {node.outputs[0]: x.mean(axis=tuple(axes) if axes else None, keepdims=keep)}


@op("ReduceSum")
def _reduce_sum(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    axes = node.attrs.get("axes")
    keep = bool(node.attrs.get("keepdims", 1))
    return {node.outputs[0]: x.sum(axis=tuple(axes) if axes else None, keepdims=keep)}


@op("ReduceMax")
def _reduce_max(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    axes = node.attrs.get("axes")
    keep = bool(node.attrs.get("keepdims", 1))
    return {node.outputs[0]: x.max(axis=tuple(axes) if axes else None, keepdims=keep)}


def _reduce_axes(node, v, ndim):
    """Reduce* 轴的统一取法：opset13 走输入张量，旧 opset 走 axes 属性。"""
    axes = node.attrs.get("axes")
    if axes is None and len(node.inputs) > 1 and node.inputs[1] in v:
        axes = np.asarray(v[node.inputs[1]]).astype(np.int64).ravel().tolist()
    if axes is None or (isinstance(axes, (list, tuple)) and len(axes) == 0):
        return None
    return tuple(int(a) % ndim for a in np.atleast_1d(axes).ravel().tolist())


@op("ReduceMin")
def _reduce_min(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    axes = _reduce_axes(node, v, x.ndim)
    keep = bool(node.attrs.get("keepdims", 1))
    return {node.outputs[0]: x.min(axis=axes, keepdims=keep)}


@op("ReduceProd")
def _reduce_prod(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    axes = _reduce_axes(node, v, x.ndim)
    keep = bool(node.attrs.get("keepdims", 1))
    return {node.outputs[0]: x.prod(axis=axes, keepdims=keep)}


@op("ReduceL2")
def _reduce_l2(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    axes = _reduce_axes(node, v, x.ndim)
    keep = bool(node.attrs.get("keepdims", 1))
    return {node.outputs[0]: np.sqrt((x * x).sum(axis=axes, keepdims=keep))}


@op("LayerNormalization")
def _layernorm(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    scale = v[node.inputs[1]].astype(np.float32, copy=False)
    bias = v[node.inputs[2]].astype(np.float32, copy=False) if len(node.inputs) > 2 else 0.0
    axis = int(node.attrs.get("axis", -1))
    eps = float(node.attrs.get("epsilon", 1e-5))
    if _FAST and _HAS_TORCH and x.dtype == np.float32:
        try:
            norm_shape = tuple(x.shape[axis:])
            return {node.outputs[0]: _n(_F.layer_norm(
                _t(x), norm_shape, _t(scale), _t(bias) if not isinstance(bias, float) else None, eps))}
        except Exception:
            pass
    mu = x.mean(axis=axis, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=axis, keepdims=True)
    return {node.outputs[0]: (x - mu) / np.sqrt(var + eps) * scale + bias}


@op("GroupNormalization")
def _groupnorm(node, v):
    """GroupNormalization：把 C 拆成 groups 组，组内按 (C/G, H, W) 归一化后仿射。

    SDXL 的 UNet 全是 GroupNorm，校准跑不过它就没法做范围分析。
    """
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    scale = v[node.inputs[1]].astype(np.float32, copy=False)
    bias = v[node.inputs[2]].astype(np.float32, copy=False) if len(node.inputs) > 2 else 0.0
    groups = int(node.attrs.get("num_groups", node.attrs.get("groups", 1)))
    eps = float(node.attrs.get("epsilon", 1e-5))
    n, c = x.shape[0], x.shape[1]
    if c % groups:
        raise ValueError(f"GroupNormalization: C={c} 不能被 groups={groups} 整除")
    g = x.reshape(n, groups, -1)
    mu = g.mean(axis=2, keepdims=True)
    var = ((g - mu) ** 2).mean(axis=2, keepdims=True)
    y = ((g - mu) / np.sqrt(var + eps)).reshape(x.shape)
    shape = (1, -1) + (1,) * (x.ndim - 2)
    return {node.outputs[0]: y * np.reshape(scale, shape) + np.reshape(bias, shape)}


@op("BatchNormalization")
def _batchnorm(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    scale = v[node.inputs[1]].astype(np.float32, copy=False)
    bias = v[node.inputs[2]].astype(np.float32, copy=False)
    mean = v[node.inputs[3]].astype(np.float32, copy=False)
    var = v[node.inputs[4]].astype(np.float32, copy=False)
    eps = float(node.attrs.get("epsilon", 1e-5))
    shape = (1, -1) + (1,) * (x.ndim - 2)
    y = (x - mean.reshape(shape)) / np.sqrt(var.reshape(shape) + eps)
    return {node.outputs[0]: y * scale.reshape(shape) + bias.reshape(shape)}


def _im2col(x, kH, kW, sh, sw, dh, dw, outH, outW):
    """(N,C,H,W) -> (N, C*kH*kW, outH*outW)，卷积的主要开销来源。"""
    N, C, H, W = x.shape
    cols = np.empty((N, C, kH, kW, outH, outW), dtype=x.dtype)
    for i in range(kH):
        i0 = i * dh
        for j in range(kW):
            j0 = j * dw
            cols[:, :, i, j, :, :] = x[:, :, i0:i0 + outH * sh:sh, j0:j0 + outW * sw:sw]
    return cols.reshape(N, C * kH * kW, outH * outW)


def _conv_nd(x, w, b, strides, pads, dilations, group):
    """2D 卷积，支持分组与空洞。"""
    N, C, H, W = x.shape
    O, Cg, kH, kW = w.shape
    sh, sw = strides[0], strides[1]
    dh, dw = dilations[0], dilations[1]
    pt, pl, pb, pr = pads[0], pads[1], pads[2], pads[3]

    if pt or pl or pb or pr:
        x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))

    Hp, Wp = x.shape[2], x.shape[3]
    outH = (Hp - (kH - 1) * dh - 1) // sh + 1
    outW = (Wp - (kW - 1) * dw - 1) // sw + 1
    if outH <= 0 or outW <= 0:
        raise ValueError(f"卷积输出尺寸非法: in={x.shape} k={w.shape} s={strides} p={pads}")

    out = np.empty((N, O, outH, outW), dtype=np.float32)
    og = O // group
    cg = C // group
    for gi in range(group):
        xg = x[:, gi * cg:(gi + 1) * cg]
        wg = w[gi * og:(gi + 1) * og]
        cols = _im2col(xg, kH, kW, sh, sw, dh, dw, outH, outW)
        res = np.matmul(wg.reshape(og, -1).astype(np.float32, copy=False), cols.astype(np.float32, copy=False))
        out[:, gi * og:(gi + 1) * og] = res.reshape(N, og, outH, outW)
    if b is not None:
        out += b.reshape(1, -1, 1, 1)
    return out


_W_CACHE = {}


def _conv2d_torch(x, w, b, strides, pads, dilations, group, weight_key=None):
    """oneDNN 快路径。只处理对称 padding + float32，其余交给 numpy。

    权重在推理期间不变，按 (节点名, 形状, 数据地址) 缓存成 torch tensor，
    避免每次卷积都重做一次 46 MB 的 from_numpy + 连续性检查。

    缓存键必须带数据地址：只用 (节点名, 形状) 的话，同一进程里换成另一张图
    （同名同形状、权重不同）会直接命中上一张图的权重——对拍、校准、基准
    全都跑在这条路径上，撞一次就是静默的错误结果。地址之外再核一个
    首尾元素指纹，防止地址被回收后复用到别的数组上。
    """
    tx = _torch.from_numpy(x if x.flags["C_CONTIGUOUS"] else np.ascontiguousarray(x))
    if weight_key is not None:
        probe = (float(w.flat[0]), float(w.flat[-1]), w.size)
        entry = _W_CACHE.get(weight_key)
        if entry is not None and entry[0] == probe:
            tw = entry[1]
        else:
            tw = _torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
            _W_CACHE[weight_key] = (probe, tw)
    else:
        tw = _torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
    tb = _torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)) if b is not None else None
    y = _F.conv2d(tx, tw, tb, stride=(int(strides[0]), int(strides[1])),
                  padding=(int(pads[0]), int(pads[1])),
                  dilation=(int(dilations[0]), int(dilations[1])), groups=int(group))
    return y.detach().numpy()


@op("Conv")
def _conv(node, v):
    # asarray 在 dtype 已匹配时零拷贝；astype 会无条件复制整块输入
    x = np.asarray(v[node.inputs[0]], dtype=np.float32)
    w = np.asarray(v[node.inputs[1]], dtype=np.float32)
    b = np.asarray(v[node.inputs[2]], dtype=np.float32) \
        if len(node.inputs) > 2 and node.inputs[2] in v else None
    a = node.attrs
    if x.ndim != 4:
        raise NotImplementedError(f"Conv 仅实现 2D，收到 {x.ndim}D")

    strides = a.get("strides", [1, 1])
    pads = a.get("pads", [0, 0, 0, 0])
    dilations = a.get("dilations", [1, 1])
    group = int(a.get("group", 1))

    symmetric = pads[0] == pads[2] and pads[1] == pads[3]
    auto_pad = a.get("auto_pad", "NOTSET")
    if _FAST and _HAS_TORCH and symmetric and auto_pad in ("NOTSET", "VALID"):
        try:
            return {node.outputs[0]: _conv2d_torch(
                x, w, b, strides, pads, dilations, group,
                weight_key=(node.name, w.shape, w.__array_interface__["data"][0]))}
        except Exception:
            pass  # 任何 torch 侧的意外都退回 numpy，正确性优先

    return {node.outputs[0]: _conv_nd(
        x, w, b, strides=strides, pads=pads, dilations=dilations, group=group,
    )}


@op("ConvTranspose")
def _conv_transpose(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    w = v[node.inputs[1]].astype(np.float32, copy=False)  # (C, O/g, kH, kW)
    a = node.attrs
    strides = a.get("strides", [1, 1])
    pads = a.get("pads", [0, 0, 0, 0])
    out_pads = a.get("output_padding", [0, 0])
    N, C, H, W = x.shape
    Cw, Og, kH, kW = w.shape
    group = int(a.get("group", 1))
    og = Og * group

    sh, sw = strides
    outH = (H - 1) * sh + kH - pads[0] - pads[2] + out_pads[0]
    outW = (W - 1) * sw + kW - pads[1] - pads[3] + out_pads[1]
    out = np.zeros((N, og, outH + pads[0] + pads[2], outW + pads[1] + pads[3]), np.float32)

    cg = C // group
    for gi in range(group):
        xg = x[:, gi * cg:(gi + 1) * cg]
        wg = w[gi * cg:(gi + 1) * cg]
        for kh in range(kH):
            for kw in range(kW):
                contrib = np.einsum("nchw,co->nohw", xg, wg[:, :, kh, kw])
                out[:, gi * Og:(gi + 1) * Og,
                    kh:kh + H * sh:sh, kw:kw + W * sw:sw] += contrib
    if pads[0] or pads[1] or pads[2] or pads[3]:
        out = out[:, :, pads[0]:out.shape[2] - pads[2], pads[1]:out.shape[3] - pads[3]]
    return {node.outputs[0]: out}


def _pool(node, v, mode):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    a = node.attrs
    kH, kW = a.get("kernel_shape", [2, 2])[:2]
    sh, sw = a.get("strides", [kH, kW])[:2]
    pt, pl, pb, pr = a.get("pads", [0, 0, 0, 0])[:4]
    N, C, H, W = x.shape
    if pt or pl or pb or pr:
        fill = -np.inf if mode == "max" else 0.0
        x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), constant_values=fill)
    Hp, Wp = x.shape[2], x.shape[3]
    outH = (Hp - kH) // sh + 1
    outW = (Wp - kW) // sw + 1
    if mode == "max":
        out = np.full((N, C, outH, outW), -np.inf, np.float32)
        for i in range(kH):
            for j in range(kW):
                out = np.maximum(out, x[:, :, i:i + outH * sh:sh, j:j + outW * sw:sw])
    else:
        out = np.zeros((N, C, outH, outW), np.float32)
        for i in range(kH):
            for j in range(kW):
                out += x[:, :, i:i + outH * sh:sh, j:j + outW * sw:sw]
        out /= (kH * kW)
    return out


@op("MaxPool")
def _maxpool(node, v):
    return {node.outputs[0]: _pool(node, v, "max")}


@op("AveragePool")
def _avgpool(node, v):
    return {node.outputs[0]: _pool(node, v, "avg")}


@op("GlobalAveragePool")
def _gap(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    return {node.outputs[0]: x.mean(axis=tuple(range(2, x.ndim)), keepdims=True)}


@op("GlobalMaxPool")
def _gmp(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    return {node.outputs[0]: x.max(axis=tuple(range(2, x.ndim)), keepdims=True)}


@op("Flatten")
def _flatten(node, v):
    x = v[node.inputs[0]]
    axis = int(node.attrs.get("axis", 1))
    lead = int(np.prod(x.shape[:axis], dtype=np.int64))
    return {node.outputs[0]: x.reshape(lead, -1)}


@op("Squeeze")
def _squeeze(node, v):
    x = v[node.inputs[0]]
    axes = node.attrs.get("axes")
    if axes is None and len(node.inputs) > 1 and node.inputs[1] in v:
        axes = np.asarray(v[node.inputs[1]]).astype(np.int64).tolist()
    return {node.outputs[0]: np.squeeze(x, axis=tuple(axes) if axes else None)}


@op("Unsqueeze")
def _unsqueeze(node, v):
    x = v[node.inputs[0]]
    axes = node.attrs.get("axes")
    if axes is None and len(node.inputs) > 1 and node.inputs[1] in v:
        axes = np.asarray(v[node.inputs[1]]).astype(np.int64).tolist()
    for a in sorted(axes or [], reverse=False):
        x = np.expand_dims(x, axis=int(a))
    return {node.outputs[0]: x}


@op("Clip")
def _clip(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    lo = node.attrs.get("min")
    hi = node.attrs.get("max")
    if lo is None and len(node.inputs) > 1 and node.inputs[1] in v:
        lo = float(np.asarray(v[node.inputs[1]]).ravel()[0])
    if hi is None and len(node.inputs) > 2 and node.inputs[2] in v:
        hi = float(np.asarray(v[node.inputs[2]]).ravel()[0])
    return {node.outputs[0]: np.clip(x, lo if lo is not None else -np.inf,
                                     hi if hi is not None else np.inf)}


@op("Split")
def _split(node, v):
    x = v[node.inputs[0]]
    axis = int(node.attrs.get("axis", 0))
    sizes = node.attrs.get("split")
    if sizes is None and len(node.inputs) > 1 and node.inputs[1] in v:
        sizes = np.asarray(v[node.inputs[1]]).astype(np.int64).tolist()
    if sizes is None:
        n = len(node.outputs)
        sizes = [x.shape[axis] // n] * n
    idx = np.cumsum([0] + [int(s) for s in sizes])
    return {node.outputs[i]: np.split(x, idx[1:-1], axis=axis)[i] for i in range(len(node.outputs))}


@op("Slice")
def _slice(node, v):
    x = v[node.inputs[0]]
    a = node.attrs
    starts, ends, axes, steps = a.get("starts"), a.get("ends"), a.get("axes"), a.get("steps")
    if starts is None:
        vals = [np.asarray(v[n]).astype(np.int64).ravel().tolist() for n in node.inputs[1:]]
        starts, ends = vals[0], vals[1]
        axes = vals[2] if len(vals) > 2 else None
        steps = vals[3] if len(vals) > 3 else None
    nd = x.ndim
    axes = axes or list(range(len(starts)))
    steps = steps or [1] * len(starts)
    sl = [slice(None)] * nd
    for s, e, ax, st in zip(starts, ends, axes, steps):
        sl[int(ax) % nd] = slice(int(s), int(e), int(st))
    return {node.outputs[0]: x[tuple(sl)]}


@op("ScatterND")
def _scatter_nd(node, v):
    data = np.asarray(v[node.inputs[0]])
    idx = np.asarray(v[node.inputs[1]]).astype(np.int64)
    upd = np.asarray(v[node.inputs[2]])
    out = data.copy()
    if idx.ndim == 0:
        return {node.outputs[0]: out}
    k = int(node.attrs.get("k", idx.shape[-1]))
    if k == data.ndim:
        for pos in np.ndindex(idx.shape[:-1]):
            coord = tuple(int(x) for x in idx[pos])
            out[coord] = upd[pos]
    else:
        # 通用形式：indices[..., k] 定位 data 的前 k 维，尾部维整块更新
        lead = idx.shape[:-1]
        for pos in np.ndindex(lead):
            coord = tuple(int(x) for x in idx[pos])
            out[coord + (slice(None),) * (data.ndim - k)] = upd[pos]
    return {node.outputs[0]: out}


@op("Gather")
def _gather(node, v):
    x = v[node.inputs[0]]
    idx = np.asarray(v[node.inputs[1]])
    axis = int(node.attrs.get("axis", 0))
    return {node.outputs[0]: np.take(x, idx.astype(np.int64), axis=axis)}


@op("Pad")
def _pad(node, v):
    x = v[node.inputs[0]]
    a = node.attrs
    pads = a.get("pads")
    if pads is None and len(node.inputs) > 1 and node.inputs[1] in v:
        pads = np.asarray(v[node.inputs[1]]).astype(np.int64).ravel().tolist()
    nd = x.ndim
    pads = [int(p) for p in pads]
    spec = [(pads[i], pads[i + nd]) for i in range(nd)]
    mode = a.get("mode", "constant")
    if mode == "constant":
        cv = 0.0
        if len(node.inputs) > 2 and node.inputs[2] in v:
            cv = float(np.asarray(v[node.inputs[2]]).ravel()[0])
        return {node.outputs[0]: np.pad(x, spec, constant_values=cv)}
    return {node.outputs[0]: np.pad(x, spec, mode="edge")}


@op("Tile")
def _tile(node, v):
    x = v[node.inputs[0]]
    reps = np.asarray(v[node.inputs[1]]).astype(np.int64).ravel().tolist()
    return {node.outputs[0]: np.tile(x, reps)}


@op("Expand")
def _expand(node, v):
    x = v[node.inputs[0]]
    shape = np.asarray(v[node.inputs[1]]).astype(np.int64).ravel().tolist()
    return {node.outputs[0]: np.broadcast_to(x, shape).copy()}


@op("Shape")
def _shape(node, v):
    x = v[node.inputs[0]]
    return {node.outputs[0]: np.asarray(x.shape, dtype=np.int64)}


@op("Identity")
def _identity(node, v):
    return {node.outputs[0]: v[node.inputs[0]]}


@op("Sqrt")
def _sqrt(node, v):
    return {node.outputs[0]: np.sqrt(v[node.inputs[0]].astype(np.float32, copy=False))}


@op("Exp")
def _exp(node, v):
    return {node.outputs[0]: np.exp(v[node.inputs[0]].astype(np.float32, copy=False))}


@op("Where")
def _where(node, v):
    """数值掩码 select：cond != 0 取 x，否则取 y（折叠期用，等价 torch.where）。"""
    cond = np.asarray(v[node.inputs[0]])
    x = v[node.inputs[1]]
    y = v[node.inputs[2]]
    return {node.outputs[0]: np.where(cond != 0, x, y)}


@op("Select")
def _select(node, v):
    cond = np.asarray(v[node.inputs[0]])
    x = v[node.inputs[1]]
    y = v[node.inputs[2]]
    return {node.outputs[0]: np.where(cond != 0, x, y)}


@op("Log")
def _log(node, v):
    return {node.outputs[0]: np.log(v[node.inputs[0]].astype(np.float32, copy=False))}


@op("Abs")
def _abs(node, v):
    return {node.outputs[0]: np.abs(v[node.inputs[0]])}


@op("Neg")
def _neg(node, v):
    return {node.outputs[0]: -v[node.inputs[0]]}


@op("Mod")
def _mod(node, v):
    a = v[node.inputs[0]]
    b = v[node.inputs[1]]
    if int(node.attrs.get("fmod", 0)):
        return {node.outputs[0]: np.fmod(a, b)}
    return {node.outputs[0]: np.mod(a, b)}


@op("Where")
def _where(node, v):
    cond = v[node.inputs[0]]
    return {node.outputs[0]: np.where(cond, v[node.inputs[1]], v[node.inputs[2]])}


@op("Equal")
def _equal(node, v):
    return {node.outputs[0]: np.equal(v[node.inputs[0]], v[node.inputs[1]])}


@op("Greater")
def _greater(node, v):
    return {node.outputs[0]: np.greater(v[node.inputs[0]], v[node.inputs[1]])}


@op("Less")
def _less(node, v):
    return {node.outputs[0]: np.less(v[node.inputs[0]], v[node.inputs[1]])}


@op("Not")
def _not(node, v):
    return {node.outputs[0]: np.logical_not(v[node.inputs[0]])}


@op("LeakyRelu")
def _leaky_relu(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    alpha = float(node.attrs.get("alpha", 0.01))
    return {node.outputs[0]: np.where(x >= 0, x, alpha * x).astype(np.float32)}


@op("HardSigmoid")
def _hard_sigmoid(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    alpha = float(node.attrs.get("alpha", 0.2))
    beta = float(node.attrs.get("beta", 0.5))
    return {node.outputs[0]: np.clip(alpha * x + beta, 0.0, 1.0).astype(np.float32)}


@op("HardSwish")
def _hard_swish(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    return {node.outputs[0]: (x * np.clip(x + 3.0, 0.0, 6.0) / 6.0).astype(np.float32)}


@op("Softplus")
def _softplus(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    return {node.outputs[0]: np.logaddexp(0.0, x).astype(np.float32)}


@op("Softsign")
def _softsign(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    return {node.outputs[0]: (x / (1.0 + np.abs(x))).astype(np.float32)}


@op("Round")
def _round(node, v):
    return {node.outputs[0]: np.round(v[node.inputs[0]].astype(np.float32, copy=False))}


@op("Reciprocal")
def _reciprocal(node, v):
    return {node.outputs[0]: 1.0 / v[node.inputs[0]].astype(np.float32, copy=False)}


@op("LogSoftmax")
def _log_softmax(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    axis = int(node.attrs.get("axis", -1))
    m = x.max(axis=axis, keepdims=True)
    z = x - m
    return {node.outputs[0]: (z - np.log(np.exp(z).sum(axis=axis, keepdims=True))).astype(np.float32)}


@op("InstanceNormalization")
def _instance_norm(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    scale = v[node.inputs[1]].astype(np.float32, copy=False)
    bias = v[node.inputs[2]].astype(np.float32, copy=False) if len(node.inputs) > 2 else 0.0
    eps = float(node.attrs.get("epsilon", 1e-5))
    spatial = tuple(range(2, x.ndim))
    mu = x.mean(axis=spatial, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=spatial, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    shape = (1, -1) + (1,) * (x.ndim - 2)
    return {node.outputs[0]: (y * scale.reshape(shape) + np.reshape(bias, shape)).astype(np.float32)}


@op("LRN")
def _lrn(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    size = int(node.attrs.get("size", 5))
    alpha = float(node.attrs.get("alpha", 1e-4))
    beta = float(node.attrs.get("beta", 0.75))
    bias = float(node.attrs.get("bias", 1.0))
    sq = x * x
    # 沿通道维滑动窗口求和：prefix[c+1] - prefix[c-1-half]
    c = x.shape[1]
    half_lo = (size - 1) // 2
    half_hi = size // 2
    prefix = np.concatenate(
        [np.zeros((x.shape[0], 1) + x.shape[2:], np.float32), np.cumsum(sq, axis=1)], axis=1)
    lo = np.clip(np.arange(c) - half_lo, 0, c)
    hi = np.clip(np.arange(c) + half_hi + 1, 0, c)
    window = prefix[:, hi] - prefix[:, lo]
    denom = (bias + (alpha / size) * window) ** beta
    return {node.outputs[0]: (x / denom).astype(np.float32)}


@op("ConstantOfShape")
def _constant_of_shape(node, v):
    shape = np.asarray(v[node.inputs[0]]).astype(np.int64).ravel().tolist()
    val = node.attrs.get("value", None)
    if val is None:
        arr = np.zeros(shape, np.float32)
    else:
        va = np.asarray(val)
        arr = np.full(shape, va.reshape(-1)[0], dtype=va.dtype if va.dtype.kind != "f" else np.float32)
    return {node.outputs[0]: arr}


@op("Trilu")
def _trilu(node, v):
    x = v[node.inputs[0]]
    upper = int(node.attrs.get("upper", 1))
    k = 0
    if len(node.inputs) > 1 and node.inputs[1] in v:
        k = int(np.asarray(v[node.inputs[1]]).reshape(-1)[0])
    h, w = x.shape[-2], x.shape[-1]
    rows = np.arange(h).reshape(-1, 1)
    cols = np.arange(w).reshape(1, -1)
    mask = (cols - rows >= k) if upper else (cols - rows <= k)
    return {node.outputs[0]: np.where(mask, x, 0).astype(x.dtype)}


def _arg_reduce(node, v, fn, name):
    x = v[node.inputs[0]]
    axis = int(node.attrs.get("axis", 0))
    keep = bool(node.attrs.get("keepdims", 1))
    last = int(node.attrs.get("select_last_index", 0))
    if last:
        rev = np.flip(x, axis=axis)
        idx = fn(rev, axis=axis)
        n = x.shape[axis]
        idx = (n - 1 - idx).astype(np.int64)
    else:
        idx = fn(x, axis=axis).astype(np.int64)
    if keep:
        idx = np.expand_dims(idx, axis=axis)
    return {node.outputs[0]: idx}


@op("ArgMax")
def _argmax(node, v):
    return _arg_reduce(node, v, np.argmax, "ArgMax")


@op("ArgMin")
def _argmin(node, v):
    return _arg_reduce(node, v, np.argmin, "ArgMin")


@op("TopK")
def _topk(node, v):
    x = v[node.inputs[0]]
    k = int(np.asarray(v[node.inputs[1]]).reshape(-1)[0])
    axis = int(node.attrs.get("axis", -1))
    largest = int(node.attrs.get("largest", 1))
    sorted_out = int(node.attrs.get("sorted", 1))
    xm = np.moveaxis(x, axis, -1)
    key = -xm if largest else xm
    idx = np.argsort(key, axis=-1, kind="stable")[..., :k]
    if not sorted_out:
        pass  # argsort 已按值有序，保持即可
    val = np.take_along_axis(xm, idx, axis=-1)
    val = np.moveaxis(val, -1, axis)
    idx = np.moveaxis(idx, -1, axis).astype(np.int64)
    out = {node.outputs[0]: val}
    if len(node.outputs) > 1:
        out[node.outputs[1]] = idx
    return out


def _resize_index(dst, in_len, out_len, scale, coord, nearest):
    if coord == "align_corners":
        src = np.arange(out_len, dtype=np.float64) * ((in_len - 1) / max(out_len - 1, 1))
    elif coord == "asymmetric":
        src = np.arange(out_len, dtype=np.float64) / scale
    else:  # half_pixel / pytorch_half_pixel
        src = (np.arange(out_len, dtype=np.float64) + 0.5) / scale - 0.5
    if nearest == "floor":
        return np.floor(src).astype(np.int64)
    if nearest == "ceil":
        return np.ceil(src).astype(np.int64)
    if nearest == "round_prefer_ceil":
        return np.floor(src + 0.5).astype(np.int64)
    return np.ceil(src - 0.5).astype(np.int64)  # round_prefer_floor (默认)


@op("Resize")
def _resize(node, v):
    x = v[node.inputs[0]].astype(np.float32, copy=False)
    mode = str(node.attrs.get("mode", "nearest"))
    coord = str(node.attrs.get("coordinate_transformation_mode", "half_pixel"))
    nearest = str(node.attrs.get("nearest_mode", "round_prefer_floor"))
    sizes = None
    scales = None
    # 前端会丢掉空输入名（roi 常为空），所以不能按固定下标取：
    # 在所有非 x 输入里找长度等于 rank 的整型向量(sizes) / 浮点向量(scales)。
    for nm in reversed(node.inputs[1:]):
        if not nm or nm not in v:
            continue
        arr = np.asarray(v[nm]).ravel()
        if arr.size != x.ndim:
            continue
        if arr.dtype.kind in "iu" and sizes is None:
            sizes = arr.astype(np.int64).tolist()
        elif arr.dtype.kind == "f" and scales is None:
            scales = arr.astype(np.float64).tolist()
    if sizes is None and len(node.inputs) > 3 and node.inputs[3] in v:
        sz = np.asarray(v[node.inputs[3]]).astype(np.int64).ravel()
        if sz.size:
            sizes = sz.tolist()
    if sizes is None and len(node.inputs) > 2 and node.inputs[2] in v:
        sc = np.asarray(v[node.inputs[2]]).astype(np.float64).ravel()
        if sc.size:
            scales = sc.tolist()
    if sizes is not None:
        out_shape = sizes
        eff = [out_shape[i] / x.shape[i] for i in range(x.ndim)]
    elif scales is not None:
        eff = scales
        out_shape = [int(np.floor(x.shape[i] * eff[i])) for i in range(x.ndim)]
    else:
        return {node.outputs[0]: x.copy()}
    # 只对最后两维（空间）做重采样；其余维必须不变
    if any(out_shape[i] != x.shape[i] for i in range(x.ndim - 2)):
        raise NotImplementedError("Resize 只支持空间维(H,W)缩放")
    out_h, out_w = out_shape[-2], out_shape[-1]
    if mode == "nearest":
        ih = np.clip(_resize_index(None, x.shape[-2], out_h, eff[-2], coord, nearest), 0, x.shape[-2] - 1)
        iw = np.clip(_resize_index(None, x.shape[-1], out_w, eff[-1], coord, nearest), 0, x.shape[-1] - 1)
        return {node.outputs[0]: x[..., ih[:, None], iw[None, :]].astype(np.float32)}
    if mode == "linear":
        def _axis_weights(in_len, out_len, scale):
            if coord == "align_corners":
                src = np.arange(out_len, dtype=np.float64) * ((in_len - 1) / max(out_len - 1, 1))
            elif coord == "asymmetric":
                src = np.arange(out_len, dtype=np.float64) / scale
            else:
                src = (np.arange(out_len, dtype=np.float64) + 0.5) / scale - 0.5
            src = np.clip(src, 0, in_len - 1)
            i0 = np.floor(src).astype(np.int64)
            i1 = np.minimum(i0 + 1, in_len - 1)
            return i0, i1, src - i0
        h0, h1, wh = _axis_weights(x.shape[-2], out_h, eff[-2])
        w0, w1, ww = _axis_weights(x.shape[-1], out_w, eff[-1])
        wh = wh.reshape((1,) * (x.ndim - 2) + (out_h, 1))
        ww = ww.reshape((1,) * (x.ndim - 2) + (1, out_w))
        top = x[..., h0, :][..., :, w0] * (1 - ww) + x[..., h0, :][..., :, w1] * ww
        bot = x[..., h1, :][..., :, w0] * (1 - ww) + x[..., h1, :][..., :, w1] * ww
        return {node.outputs[0]: (top * (1 - wh) + bot * wh).astype(np.float32)}
    raise NotImplementedError(f"Resize 不支持 mode={mode!r}")


def run_graph(graph, feeds: dict, shapes: dict = None) -> dict:
    """顺序执行整张图，返回输出张量。"""
    vals = {}
    for k, a in graph.weights.items():
        vals[k] = np.asarray(a) if hasattr(a, "shape") else a
    vals.update({k: np.asarray(v) for k, v in feeds.items()})

    for node in graph.topo():
        fn = OPS.get(node.type)
        if fn is None:
            raise NotImplementedError(f"numpy 执行器未实现算子 {node.type}（节点 {node.name}）")
        vals.update(fn(node, vals))

    outs = {}
    for t in graph.outputs:
        if t.name not in vals:
            raise KeyError(f"输出 {t.name} 未被任何算子产出")
        outs[t.name] = vals[t.name]
    return outs
