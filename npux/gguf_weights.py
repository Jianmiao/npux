"""GGUF → decode 图权重注入（W8b 的 GGUF 分支）。

decode 图是「结构 + 权重」焊死的 ONNX，所以 GGUF 不必重新导出，直接替换 initializer。
难点全在「GGUF 的张量跟 HF 不是同一套布局」，实测出三条规律（都不是猜的，逐张量对拍出来的）：

1. **norm 整体 +1**：GGUF 里 RMSNorm 权重存成 `w+1`（全正，量化更稳）。
   但**注入时不加减**：我们的图上存的也是有效尺度 `1+w`，GGUF 正好同口径，原样搬即可。
   （早期按直觉减 1，full 层 cos 从 0.9994 掉到 0.9757，已回退。）
   `linear_attn.norm` 同样原样。
2. **偶奇拆半**：线性注意力相关张量按某个轴把顺序重排成「前一半=原偶数位、后一半=原奇数位」。
   实测位置：`in_proj_qkv` 的 k 半（轴 0，块 128）、`in_proj_z`（轴 0，块 128）、
   `out_proj`（轴 1，块 128）、`in_proj_a/b`（轴 0，块 1）、`dt_bias`（轴 0，块 1）、
   `A_log`（轴 0，块 1）。
3. **A_log 换了参数化**：GGUF 的 `ssm_a` 存的是 `-exp(A_log)`，要 log 回去。
4. **conv1d 分块重排**：128 行一块整体搬位置（块内顺序不变）。

另外 GGUF 一律 [out, in]，decode 图一律 [in, out]，需要转置。

`conv1d` 还有第四条规律：**128 行一块的块级重排**（见 `_conv_block_order`）。
它和上面那个「偶奇拆半」不是一回事——块内顺序完全不变，只是整块搬位置，
所以按元素做偶奇还原只会把数据搅得更乱。还原之后 conv 是逐元素精确的
（GGUF 里它是 F32，没有量化误差，cos=1.000000、max|diff|=0）。
"""

from __future__ import annotations

import os

import numpy as np

# 线性注意力层（24 层）三段图里的固定名 → GGUF 键
LINEAR_PREFIX = {
    "w_qkv": "attn_qkv.weight",
    "w_z": "attn_gate.weight",
    "w_b": "ssm_beta.weight",
    "w_a": "ssm_alpha.weight",
    "w_ln": "attn_norm.weight",
    "dt_bias": "ssm_dt.bias",
    "neg_a": "ssm_a",
    "w_conv": "ssm_conv1d.weight",
}
LINEAR_RECUR = {"norm_w": "ssm_norm.weight"}
LINEAR_SUFFIX_BY_SHAPE = {
    (4096, 2560): "ssm_out.weight",
    (9216, 2560): "ffn_down.weight",
}
LINEAR_SUFFIX_GATE_UP = ("ffn_gate.weight", "ffn_up.weight")

# full-attention 层（8 层）单图里的固定名 → GGUF 键
FULL = {
    "w_q": "attn_q.weight",
    "w_k": "attn_k.weight",
    "w_v": "attn_v.weight",
    "w_o": "attn_output.weight",
    "w_qn": "attn_q_norm.weight",
    "w_kn": "attn_k_norm.weight",
    "w_ln": "attn_norm.weight",
    "w_pln": "post_attention_norm.weight",
    "w_gate": "ffn_gate.weight",
    "w_up": "ffn_up.weight",
    "w_down": "ffn_down.weight",
}

# 图上的 norm 权重已经是「有效尺度」= 1 + 原始权重（Qwen3.5 用 (1+w) 的 RMSNorm），
# 而 GGUF 存的正好也是这个有效尺度 —— 所以 norm 一律原样注入，不做任何加减。
MINUS_ONE = set()

# 默认不注入的槽：留空。conv1d 的块级重排规律已经解出来（见 _conv_block_order），
# 不需要再靠模板兜底。
KEEP_DEFAULT = set()

_BLK = [0]

# conv1d 的重排粒度：GGUF 以 128 行（=1 个 head 的通道数）为一块整体搬运，块内顺序不变。
_CONV_BLOCK = 128


def _conv_block_order(nb):
    """conv1d 的块级置换：返回 order，使 `hf_block[i] = gguf_block[order[i]]`。

    实测 L0/L1/L4/L5/L8 五层完全一致（精确行匹配，p 是双射、块内偏移不变），
    所以这是转换器的固定常量，不是逐层噪声。形状为 64 块（8192 行）时：

        [0..32] 原序  →  [34,36,…,62]  →  [33,35,…,63]

    也就是「前 33 块不动，其后 31 块按偶数块、奇数块拆成两段」。33 这个偏移不是
    半程 64/2=32，实测就是 33（第 32 块确实原地不动）。
    """
    half = nb // 2 + 1
    return list(range(half)) + list(range(half + 1, nb, 2)) + list(range(half, nb, 2))


def _unpermute_conv(w):
    """把 GGUF 的 conv1d 行序还原成 HF 顺序。"""
    rows = np.ascontiguousarray(w.reshape(w.shape[0], -1))
    if rows.shape[0] % _CONV_BLOCK:
        raise ValueError(f"conv1d 行数 {rows.shape[0]} 不是 {_CONV_BLOCK} 的整数倍，布局未知")
    nb = rows.shape[0] // _CONV_BLOCK
    order = _conv_block_order(nb)
    out = np.empty_like(rows)
    out.reshape(nb, _CONV_BLOCK, -1)[order] = rows.reshape(nb, _CONV_BLOCK, -1)
    return out.reshape(w.shape)


def _unint(a, axis=0, block=1):
    """前一半是偶数块、后一半是奇数块 —— 还原成自然顺序。"""
    m = np.moveaxis(a, axis, 0)
    nb = m.shape[0] // block
    if nb < 2 or nb % 2 or m.shape[0] % block:
        return a
    r = m.reshape(nb, block, *m.shape[1:])
    half = nb // 2
    out = np.empty_like(r)
    out[0::2] = r[:half]
    out[1::2] = r[half:]
    return np.moveaxis(out.reshape(m.shape), 0, axis)


def _hf_layout(gguf, key, layer):
    """取 GGUF 张量并还原成 HF 的 [out, in] 布局（f32）。"""
    w = np.asarray(gguf.tensor(f"blk.{layer}.{key}"), dtype=np.float32)

    if key == "attn_qkv.weight":
        # q 半原样，k 半要偶奇还原
        half = w.shape[0] // 2
        w = np.concatenate([w[:half], _unint(w[half:], 0, 128)], axis=0)
    elif key == "attn_gate.weight":
        w = _unint(w, 0, 128)
    elif key == "ssm_out.weight":
        w = _unint(w, 1, 128)
    elif key in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_dt.bias"):
        w = _unint(w, 0, 1)
    elif key == "ssm_a":
        # GGUF 存的直接就是 -exp(A_log)，跟图上 neg_a 同一套参数化，只是顺序被偶奇打散
        w = _unint(w, 0, 1)
    elif key == "ssm_conv1d.weight":
        # 先还原块级行序，再 reshape 成 [out,1,1,4]
        w = _unpermute_conv(w).reshape(w.shape[0], 1, 1, w.shape[1])
    elif key == "ssm_norm.weight":
        pass
    return w


def _fit(arr, want, dtype):
    """把 HF 布局的张量搬到图上要的形状。"""
    want = tuple(want)
    if arr.shape == want:
        pass
    elif arr.ndim == 2 and arr.T.shape == want:
        arr = arr.T
    elif arr.ndim == 2 and want[-1] == arr.shape[0] and arr.shape[1] == want[0]:
        arr = arr.T
    elif arr.ndim == 1 and want[-1] == arr.shape[0] and int(np.prod(want)) % arr.size == 0:
        arr = np.broadcast_to(arr, want)
    elif arr.size == int(np.prod(want)):
        arr = arr.reshape(want)
    else:
        raise ValueError(f"形状对不上：{arr.shape} → {want}")
    return np.ascontiguousarray(arr.astype(dtype))


def _sig_follows(model, out_name, depth=6):
    frontier = {out_name}
    seen = set()
    for _ in range(depth):
        nxt = set()
        for n in model.graph.node:
            if any(i in frontier for i in n.input):
                if n.op_type == "Sigmoid":
                    return True
                nxt.update(n.output)
        frontier = nxt - seen
        seen |= nxt
        if not frontier:
            break
    return False


def suffix_slots(model):
    """suffix 图里 4 个大权重的 initializer 名 → GGUF 键（gate/up 用 Sigmoid 判）。"""
    slots = {}
    big = {}
    for i in model.graph.initializer:
        d = tuple(i.dims)
        if len(d) == 2 and min(d) >= 2560:
            big.setdefault(d, []).append(i.name)
        elif d == (2560,):
            slots[i.name] = "post_attention_norm.weight"
    for d, names in big.items():
        if d in LINEAR_SUFFIX_BY_SHAPE:
            for nm in names:
                slots[nm] = LINEAR_SUFFIX_BY_SHAPE[d]
    for nm in big.get((2560, 9216), []):
        out = None
        for n in model.graph.node:
            if n.op_type == "MatMul" and nm in n.input:
                out = n.output[0]
                break
        slots[nm] = LINEAR_SUFFIX_GATE_UP[0] if (out and _sig_follows(model, out)) else LINEAR_SUFFIX_GATE_UP[1]
    return slots


def patch(template, out, gguf, layer, family=None, keep=KEEP_DEFAULT):
    """把 template 的权重换成 gguf 第 layer 层的，写 out。返回 [(slot, gguf_key, shape)]。"""
    import onnx

    m = onnx.load(template, load_external_data=False)
    if family is None:
        b = os.path.basename(template)
        family = ("full" if b.startswith("dec_full") else "prefix" if b.startswith("dec_prefix")
                  else "recur" if b.startswith("recur_step") else "suffix")
    slots = {"prefix": LINEAR_PREFIX, "recur": LINEAR_RECUR, "full": FULL}.get(family) or suffix_slots(m)

    by_name = {i.name: i for i in m.graph.initializer}
    done = []
    for nm, key in slots.items():
        init = by_name.get(nm)
        if init is None or key in (keep or ()):
            continue
        arr = _hf_layout(gguf, key, layer)
        if key in MINUS_ONE:
            arr = arr - 1.0
        dt = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        proto = onnx.numpy_helper.from_array(_fit(arr, init.dims, dt), nm)
        m.graph.initializer.remove(init)
        m.graph.initializer.append(proto)
        done.append((nm, key, tuple(init.dims)))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    onnx.save(m, out)
    return done