"""图级重写：把 NPU 端没有对应层的算子拆成已有层。

第一条实现是 Einsum —— 它在 attention 和各类自定义导出里频率高。
不写「假装支持」的转发层，而是拆成 Transpose / Reshape / MatMul / ReduceSum，
这四类在 NPU 上都有原生层（P0-1 探针已验证 15 个算子全 supported）。

支持：
    · 单操作数：`ij->ji`（转置）、`ij->i`（求和）、`ij->`（全和）
    · 两操作数：矩阵乘、批量矩阵乘、attention 的 `bhqd,bhkd->bhqk`、
      外积 `i,j->ij`、点积 `i,i->`
    · `...` 省略号按各操作数 rank 展成具名标签
不支持（明确报错，绝不出错结果）：
    · 同一操作数内标签重复（`ii->i` 取对角）
    · 输出里出现输入里没有的标签
"""
from __future__ import annotations

from ..ir import Op


class RewriteError(RuntimeError):
    pass


def _expand(term: str, rank: int, n_batch: int | None = None) -> list[str]:
    """把 `...` 展开成具名标签 BS0/BS1/...，与 rank 对齐（右对齐）。"""
    n_lab = len(term.replace("...", ""))
    if "..." not in term:
        if n_lab != rank:
            raise RewriteError(f"einsum 项 {term!r} 维数 {n_lab} 与张量 rank {rank} 不符")
        return list(term)
    ell = rank - n_lab
    if ell < 0:
        raise RewriteError(f"einsum 项 {term!r} 维数 {n_lab} 超过 rank {rank}")
    pre, post = term.split("...")
    return list(pre) + [f"B{i}" for i in range(ell)] + list(post)


def decompose_einsum(op: Op, shape_of) -> tuple[list[Op], dict]:
    """返回 (替换用的算子列表, 新张量形状表)。"""
    eq = str(op.attrs.get("equation", "")).replace(" ", "")
    if not eq:
        raise RewriteError(f"Einsum {op.name} 缺 equation")
    explicit_out = "->" in eq
    lhs = eq.split("->")[0]
    terms = lhs.split(",")
    if len(terms) != len(op.inputs):
        raise RewriteError(f"Einsum {op.name}: equation 项数 {len(terms)} != 输入数 {len(op.inputs)}")
    if len(terms) > 2:
        raise RewriteError(f"Einsum {op.name}: 暂只支持 1~2 个操作数，实际 {len(terms)}")

    shp = [tuple(shape_of(t)) for t in op.inputs]
    labels = [_expand(t, len(s)) for t, s in zip(terms, shp)]
    for lab in labels:
        if len(set(lab)) != len(lab):
            raise RewriteError(f"Einsum {op.name}: 操作数内标签重复（对角/迹），暂不支持：{lab}")

    # ---- 输出标签 ----
    if explicit_out:
        rhs = eq.split("->")[1]
        if "..." in rhs:
            n_b = len([l for l in labels[0] if l.startswith("B")])
            out_labels = [f"B{i}" for i in range(n_b)] + list(rhs.replace("...", ""))
        else:
            out_labels = list(rhs)
    else:
        from collections import Counter
        cnt = Counter(l for lab in labels for l in lab)
        out_labels = sorted(l for l, n in cnt.items() if n == 1)

    # ---- 尺寸表：label -> dim ----
    dim = {}
    for lab, s in zip(labels, shp):
        for l, d in zip(lab, s):
            if l in dim and dim[l] != d:
                raise RewriteError(
                    f"Einsum {op.name}: 标签 {l!r} 在两侧维数不一致（{dim[l]} vs {d}），需广播，暂不支持")
            dim[l] = d
    for l in out_labels:
        if l not in dim:
            raise RewriteError(f"Einsum {op.name}: 输出标签 {l!r} 不在任何输入里")
    out_shape = tuple(dim[l] for l in out_labels)

    # IR 侧张量不支持 0 维（标量），标量输出（如 `i,i->` 点积）明确报错，
    # 不硬凑成 (1,) 去骗过导出器 —— 形状语义会跟 ONNX 声明不一致
    if not out_shape:
        raise RewriteError(
            f"Einsum {op.name}: 输出是 0 维标量（{eq}），NPU IR 不支持 0 维张量，"
            "请在上游保留一维或改用 ReduceSum 后接 Squeeze 之外的形式")

    ops: list[Op] = []
    sizes: dict[str, tuple] = {}
    nm = op.name
    out_name = op.outputs[0]

    def _emit(t, ins, oshape_, **attrs):
        name = f"{nm}/e{len(ops)}_{t.lower()}"
        ops.append(Op(type=t, name=name, inputs=list(ins), outputs=[name], attrs=dict(attrs)))
        sizes[name] = tuple(oshape_)
        return name

    def _drop(tensor, labs, s, drop):
        ax = [i for i, l in enumerate(labs) if l in drop]
        if not ax:
            return tensor, labs, s
        keep = [l for l in labs if l not in drop]
        kshape = tuple(s[i] for i in range(len(labs)) if i not in ax)
        return _emit("ReduceSum", [tensor], kshape, axes=ax, keepdims=0), keep, kshape

    def _perm(tensor, labs, s, target):
        p = [labs.index(l) for l in target]
        if p == list(range(len(labs))):
            return tensor, s
        tshape = tuple(s[i] for i in p)
        return _emit("Transpose", [tensor], tshape, perm=p), tshape

    def _reshape(tensor, shape):
        return _emit("Reshape", [tensor], shape, shape=list(shape), special_zero=False)

    # ---- 单操作数 ----
    if len(labels) == 1:
        lab, s = labels[0], shp[0]
        t, lab, s = _drop(op.inputs[0], lab, s, [l for l in lab if l not in out_labels])
        t, s = _perm(t, lab, s, [l for l in out_labels if l in lab])
        if not out_labels:
            t = _reshape(t, ())
        return _finalize(ops, sizes, t, out_name, out_shape)

    # ---- 两操作数 ----
    a_lab, b_lab = labels[0], labels[1]
    a_s, b_s = shp[0], shp[1]
    batch = [l for l in a_lab if l in b_lab and l in out_labels]
    contract = [l for l in a_lab if l in b_lab and l not in out_labels]
    free_a = [l for l in a_lab if l not in b_lab and l in out_labels]
    free_b = [l for l in b_lab if l not in a_lab and l in out_labels]

    a, a_lab, a_s = _drop(op.inputs[0], a_lab, a_s,
                          [l for l in a_lab if l not in b_lab and l not in out_labels])
    b, b_lab, b_s = _drop(op.inputs[1], b_lab, b_s,
                          [l for l in b_lab if l not in a_lab and l not in out_labels])

    a, a_s = _perm(a, a_lab, a_s, batch + free_a + contract)
    b, b_s = _perm(b, b_lab, b_s, batch + contract + free_b)

    nb, nfa, nk, nfb = len(batch), len(free_a), len(contract), len(free_b)
    B = 1
    for i in range(nb):
        B *= a_s[i]
    FA = 1
    for i in range(nb, nb + nfa):
        FA *= a_s[i]
    K = 1
    for i in range(nb + nfa, nb + nfa + nk):
        K *= a_s[i]
    FB = 1
    for i in range(nb + nk, nb + nk + nfb):
        FB *= b_s[i]

    mid_labels = batch + free_a + free_b
    mid_shape = tuple(a_s[batch.index(l)] if l in batch else a_s[nb + free_a.index(l)]
                      for l in batch + free_a) + \
                tuple(b_s[nb + nk + free_b.index(l)] for l in free_b)

    if B == 1:
        a2 = _reshape(a, (FA, K)) if (FA, K) != a_s else a
        b2 = _reshape(b, (K, FB)) if (K, FB) != b_s else b
        mm = _emit("MatMul", [a2, b2], (FA, FB))
        mm_shape = (FA, FB)
    else:
        a3 = _reshape(a, (B, FA, K)) if (B, FA, K) != a_s else a
        b3 = _reshape(b, (B, K, FB)) if (B, K, FB) != b_s else b
        mm = _emit("MatMul", [a3, b3], (B, FA, FB))
        mm_shape = (B, FA, FB)

    t = _reshape(mm, mid_shape) if mid_shape != mm_shape else mm
    t, t_s = _perm(t, mid_labels, mid_shape, out_labels) if mid_labels != out_labels else (t, mid_shape)
    if not out_labels:
        t = _reshape(t, ())
    return _finalize(ops, sizes, t, out_name, out_shape)


def _finalize(ops, sizes, last, out_name, out_shape):
    sizes[out_name] = tuple(out_shape)
    if last != out_name:
        ops.append(Op(type="Identity", name=f"{out_name}/identity_out",
                      inputs=[last], outputs=[out_name], attrs={}))
    return ops, sizes
