"""架构构造器公共件：shape 常量、Gelu、RoPE、GQA 展开、RMSNorm。

设计约束：
- 只用 bench/s2_query_network.json 里已标定的算子（26 种），保证构造出来的图 NPU 能直接吃。
  所以 Gelu 用 Erf 展开而不是直接写 Gelu 层，RMSNorm 用 Pow/ReduceMean/Sqrt/Div 搭。
- 每个中间张量都必须登记 shape：IR v11 导出时每个 port 都要写 dims。
"""

import numpy as np

SQRT2 = 1.4142135623730951


def reshape(b, name, src, shape, dtype="float32"):
    b.add_weight(f"{name}.shape", np.array(shape, np.int64))
    # 传名字而不是 add_weight 返回的 Tensor：执行器按字符串查值
    b.add_op("Reshape", [src, f"{name}.shape"], [f"{name}.out"], name=name)
    b.set_shape(f"{name}.out", shape, dtype)
    return f"{name}.out"


def transpose(b, name, src, perm, out_shape):
    b.add_op("Transpose", [src], [f"{name}.out"], name=name, perm=list(perm))
    b.set_shape(f"{name}.out", out_shape, "float32")
    return f"{name}.out"


def slice_(b, name, src, start, end, axis, out_shape):
    b.add_weight(f"{name}.starts", np.array([start], np.int64))
    b.add_weight(f"{name}.ends", np.array([end], np.int64))
    b.add_weight(f"{name}.axes", np.array([axis], np.int64))
    b.add_op("Slice", [src, f"{name}.starts", f"{name}.ends", f"{name}.axes"],
             [f"{name}.out"], name=name)
    b.set_shape(f"{name}.out", out_shape, "float32")
    return f"{name}.out"


def mul(b, name, x, y, shape):
    b.add_op("Mul", [x, y], [f"{name}.out"], name=name)
    b.set_shape(f"{name}.out", shape)
    return f"{name}.out"


def add(b, name, x, y, shape):
    b.add_op("Add", [x, y], [f"{name}.out"], name=name)
    b.set_shape(f"{name}.out", shape)
    return f"{name}.out"


def div(b, name, x, y, shape):
    b.add_op("Div", [x, y], [f"{name}.out"], name=name)
    b.set_shape(f"{name}.out", shape)
    return f"{name}.out"


def matmul(b, name, x, y, shape):
    b.add_op("MatMul", [x, y], [f"{name}.out"], name=name)
    b.set_shape(f"{name}.out", shape)
    return f"{name}.out"


def concat(b, name, parts, axis, out_shape):
    """Concat。注意各 part 必须是不同的 port：vpux 会拒掉同一个 port 重复引用。"""
    b.add_op("Concat", list(parts), [f"{name}.out"], name=name, axis=int(axis))
    b.set_shape(f"{name}.out", out_shape)
    return f"{name}.out"


def rename_out(b, old, new):
    """把某个张量的生产者改名。构造器要给出统一输出名时用。"""
    for op in b.ops:
        if old in op.outputs:
            op.outputs[op.outputs.index(old)] = new
            return True
    return False


def linear(b, name, x, w, bias_arr, out_shape):
    """y = x @ W + b。W 的 shape 是 (in, out)。"""
    b.add_weight(f"{name}.weight", w)
    t = matmul(b, f"{name}.mm", x, f"{name}.weight", out_shape)
    if bias_arr is None:
        return t
    b.add_weight(f"{name}.bias", bias_arr)
    return add(b, f"{name}.add", t, f"{name}.bias", out_shape)


def layernorm(b, name, x, w, bias_arr, shape, eps=1e-12):
    b.add_weight(f"{name}.weight", w)
    b.add_weight(f"{name}.bias", bias_arr)
    b.add_op("LayerNormalization", [x, f"{name}.weight", f"{name}.bias"],
             [f"{name}.out"], name=name, axis=-1, epsilon=float(eps))
    b.set_shape(f"{name}.out", shape)
    return f"{name}.out"


def gelu(b, name, x, shape):
    """0.5 * x * (1 + erf(x / sqrt2))，展开成 Erf，避免引入 NPU 没有的 Gelu 层。"""
    b.add_weight(f"{name}.inv_sqrt2", np.array(1.0 / SQRT2, np.float32))
    # x/sqrt2 == x * (1/sqrt2)；写成 Div 会变成 x*sqrt2
    d = mul(b, f"{name}.div", x, f"{name}.inv_sqrt2", shape)
    b.add_op("Erf", [d], [f"{name}.erf"], name=f"{name}.erf")
    b.set_shape(f"{name}.erf", shape)
    b.add_weight(f"{name}.one", np.array(1.0, np.float32))
    s = add(b, f"{name}.add1", f"{name}.erf", f"{name}.one", shape)
    b.add_weight(f"{name}.half", np.array(0.5, np.float32))
    h = mul(b, f"{name}.half_mul", x, f"{name}.half", shape)
    return mul(b, f"{name}.out", h, s, shape)


def softmax(b, name, x, shape, axis=-1):
    b.add_op("Softmax", [x], [f"{name}.out"], name=name, axis=axis)
    b.set_shape(f"{name}.out", shape)
    return f"{name}.out"


def rmsnorm(b, name, x, w, shape, eps=1e-6):
    """RMSNorm = x / sqrt(mean(x^2) + eps) * w，用 Pow/ReduceMean/Add/Sqrt/Div 搭。"""
    b.add_weight(f"{name}.weight", w)
    two = b.add_weight(f"{name}.two", np.array(2.0, np.float32))
    p = mul(b, f"{name}.pow", x, x, shape)          # x^2
    m = b.add_op("ReduceMean", [p], [f"{name}.mean"], name=f"{name}.mean",
                 axes=[-1], keepdims=1)
    b.set_shape(f"{name}.mean", shape[:-1] + (1,))
    b.add_weight(f"{name}.eps", np.array(eps, np.float32))
    a = add(b, f"{name}.add_eps", f"{name}.mean", f"{name}.eps", shape[:-1] + (1,))
    s = b.add_op("Sqrt", [a], [f"{name}.sqrt"], name=f"{name}.sqrt")
    b.set_shape(f"{name}.sqrt", shape[:-1] + (1,))
    d = div(b, f"{name}.div", x, f"{name}.sqrt", shape)
    return mul(b, f"{name}.out", d, f"{name}.weight", shape)


def rope_tables(seq, head_dim, theta=10000.0):
    """预先算好 cos/sin，形状 (seq, head_dim//2)，建图时当常量塞进去。"""
    half = head_dim // 2
    inv = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) / half))
    pos = np.arange(seq, dtype=np.float64)[:, None]
    ang = pos * inv[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(b, name, x, cos, sin, batch, seq, heads, hd):
    """x: (B, heads, S, hd)，按最后一维做旋转。

    rotate_half(x) = concat(-x[..., hd/2:], x[..., :hd/2])
    out = x * cos + rotate_half(x) * sin
    cos/sin 广播到 (1,1,S,hd)：把 (S, hd/2) 复制一份拼成 (S, hd)
    """
    half = hd // 2
    shape_in = (batch, heads, seq, hd)
    # rotate_half 不用 Slice+Concat：vpux 对 Slice 输出的 dim 判为动态，
    # 接 Concat 会崩在 concat_shape_inference 的 merge_into（实测，Slice 单独或接 Mul 都正常）。
    # 改用 Gather 做置换 + Mul 打符号：[half:hd, 0:half] 取出来，前 half 个乘 -1。
    idx = np.array(list(range(half, hd)) + list(range(0, half)), np.int64)
    b.add_weight(f"{name}.idx", idx)
    b.add_op("Gather", [x, f"{name}.idx"], [f"{name}.g"],
             name=f"{name}.gather", axis=3)
    b.set_shape(f"{name}.g", shape_in)
    sign = np.concatenate([-np.ones(half, np.float32), np.ones(half, np.float32)])
    b.add_weight(f"{name}.sign", sign)
    rot = mul(b, f"{name}.rot", f"{name}.g", f"{name}.sign", shape_in)

    cos2 = np.concatenate([cos, cos], axis=-1).reshape(1, 1, seq, hd).astype(np.float32)
    sin2 = np.concatenate([sin, sin], axis=-1).reshape(1, 1, seq, hd).astype(np.float32)
    b.add_weight(f"{name}.cos", cos2)
    b.add_weight(f"{name}.sin", sin2)
    a = mul(b, f"{name}.mul_cos", x, f"{name}.cos", shape_in)
    c = mul(b, f"{name}.mul_sin", rot, f"{name}.sin", shape_in)
    return add(b, f"{name}.out", a, c, shape_in)


def apply_rope_src(b, name, x, cos_src, sin_src, batch, seq, heads, hd):
    """同 apply_rope，但 cos/sin 已经是图上现成的张量名（形状 (1,1,seq,hd)）。

    带 KV cache 的 decode 每步位置都不同，位置信息没法烘成常量，只能当图输入喂进来。
    这也避开了「用运行时 int 索引去 Gather 位置表」——那类整型图输入会让导出器
    解析不出静态形状。
    """
    half = hd // 2
    shape_in = (batch, heads, seq, hd)
    idx = np.array(list(range(half, hd)) + list(range(0, half)), np.int64)
    b.add_weight(f"{name}.idx", idx)
    b.add_op("Gather", [x, f"{name}.idx"], [f"{name}.g"], name=f"{name}.gather", axis=3)
    b.set_shape(f"{name}.g", shape_in)
    sign = np.concatenate([-np.ones(half, np.float32), np.ones(half, np.float32)])
    b.add_weight(f"{name}.sign", sign)
    rot = mul(b, f"{name}.rot", f"{name}.g", f"{name}.sign", shape_in)
    a = mul(b, f"{name}.mul_cos", x, cos_src, shape_in)
    c = mul(b, f"{name}.mul_sin", rot, sin_src, shape_in)
    return add(b, f"{name}.out", a, c, shape_in)


def repeat_kv(b, name, x, batch, kv_heads, heads, seq, hd):
    """GQA：把 kv 头重复到和 q 头数一致。全用 Reshape+Concat，不依赖 Tile。

    注意：Concat 的输入不能是同一个 port 重复引用 —— vpux 会报
    `Check 'TRShape::merge_into(output_shape, in_copy)' failed`（实测）。
    所以第 2 份起用 Mul(x, 1.0) 复制出一个独立 port，数值不变。
    """
    if kv_heads == heads:
        return x, (batch, kv_heads, seq, hd)
    rep = heads // kv_heads
    cur_shape = (batch, kv_heads, seq, hd)
    # 先插一个维度再拼：等价于沿 head 维复制 rep 次
    e = reshape(b, f"{name}.exp0", x, (batch, kv_heads, 1, seq, hd))
    e1 = (batch, kv_heads, 1, seq, hd)
    parts = [e]
    if rep > 1:
        b.add_weight(f"{name}.one", np.array(1.0, np.float32))
        for i in range(1, rep):
            parts.append(mul(b, f"{name}.dup{i}", e, f"{name}.one", e1))
    cat = b.add_op("Concat", parts, [f"{name}.cat"], name=f"{name}.cat", axis=2)[0]
    big = (batch, kv_heads, rep, seq, hd)
    b.set_shape(f"{name}.cat", big)
    out = reshape(b, f"{name}.flat", f"{name}.cat", (batch, kv_heads * rep, seq, hd))
    return out, (batch, kv_heads * rep, seq, hd)
