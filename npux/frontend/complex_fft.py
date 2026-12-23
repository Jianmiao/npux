"""Z29：FFT / STFT 复数值在导出期的实数矩阵乘复写。

NPUX IR 只有实数张量、没有复数 dtype，也没有 ``fft_rfft`` / ``fft_irfft`` /
``stft`` 这类谱算子。这里沿用 X39 FNet 的做法：在 torch.export 之后、分区之前，
把只消费 ``.real`` / ``.imag`` / ``.abs`` / ``.conj`` / ``view_as_real`` 的
实数谱节点改写成「DFT cos/sin 矩阵右乘」，复数节点在改写中直接拆成 (re, im)
两路实数节点并擦除。所有长度都来自导出图的静态 shape，因此对任意输入形状/
任意 n_fft/dim/norm 都是同一套通用分解；三角函数表随后由 ``trig_fold`` 折成
f32 常量权重，运行时只走既有 MatMul/Mul/Add 等 NPU 算子。

支持：
* ``torch.fft.rfft``（任意 dim / n / norm，含补齐与截断）
* ``torch.fft.irfft``（任意 dim / n / norm，正确 Hermitian 对称权重）
* ``torch.stft``（任意 n_fft/hop_length/win_length/window/normalized/onesided）
* 复数消费者：``real`` / ``imag`` / ``abs`` / ``conj`` / ``view_as_real``

若图里存在无法安全改写的复数节点（例如复数直接作为图输出，或复数逐元素
运算），整个函数返回 0、不修改导出图，由既有边界测试显式回退。
"""

from __future__ import annotations

import math

import torch
import torch.fx as fx

_RFFT = ("aten.fft_rfft.default", "aten.fft_rfft")
_IRFFT = ("aten.fft_irfft.default", "aten.fft_irfft")
_STFT = ("aten.stft.default", "aten.stft")
_COMPLEX_USERS = {
    "aten.real.default", "aten.real",
    "aten.imag.default", "aten.imag",
    "aten.abs.default", "aten.abs",
    "aten.conj.default", "aten.conj", "aten._conj.default", "aten._conj",
    "aten.view_as_real.default", "aten.view_as_real",
}


def _target(node) -> str:
    return str(getattr(node, "target", ""))


def _is_complex_val(val) -> bool:
    return isinstance(val, torch.Tensor) and val.is_complex()


def _prod(xs) -> int:
    out = 1
    for v in xs:
        out *= int(v)
    return out


class _Abort(Exception):
    pass


def apply_complex_fft_rewrite(ep) -> int:
    """原地改写导出图中的实数 FFT/STFT 复数链；返回改写的谱节点个数。"""
    try:
        graph = ep.graph
    except Exception:
        return 0
    if graph is None:
        return 0
    nodes = list(graph.nodes)
    graph_outputs = set()
    for n in nodes:
        if n.op == "output":
            for ref in n.args:
                if isinstance(ref, fx.Node):
                    graph_outputs.add(ref.name)
                elif isinstance(ref, (list, tuple)):
                    for r in ref:
                        if isinstance(r, fx.Node):
                            graph_outputs.add(r.name)

    complex_nodes = [n for n in nodes if _is_complex_val((n.meta or {}).get("val"))]
    if not complex_nodes:
        return 0

    # ---- 资格检查：所有复数节点都必须是可改写的生产者，且没有复数逃逸 ----
    for n in complex_nodes:
        if n.op != "call_function":
            return 0
        tgt = _target(n)
        if tgt not in _RFFT and tgt not in _IRFFT and tgt not in _STFT:
            return 0
        if n.name in graph_outputs:
            return 0
        for u in n.users:
            if _target(u) not in _COMPLEX_USERS and _target(u) not in _IRFFT:
                return 0
        val = (n.meta or {}).get("val")
        if val is None or any(not isinstance(d, int) for d in val.shape):
            return 0
    # 消费者节点自身的输出不得是复数（例如 real 的输出不是复数；若图上还有其它复数）
    for n in complex_nodes:
        for u in n.users:
            if u.op != "call_function":
                return 0
            if _is_complex_val((u.meta or {}).get("val")):
                # 只有 conj/_conj 输出仍是复数；它必须被谱生产者消费且不能逃逸
                if _target(u) not in ("aten.conj.default", "aten.conj",
                                      "aten._conj.default", "aten._conj"):
                    return 0
                if u.name in graph_outputs:
                    return 0
                for uu in u.users:
                    if uu.op != "call_function" or _target(uu) not in _IRFFT:
                        return 0
    # irfft 的复数输入必须是可拆成 (re, im) 的图内节点
    for n in complex_nodes:
        if _target(n) in _IRFFT:
            src = n.args[0] if n.args else None
            if not isinstance(src, fx.Node) or src not in complex_nodes:
                return 0
    # stft 参数：只改写 return_complex=True 且 window 为常量/图节点的形态
    for n in complex_nodes:
        if _target(n) in _STFT:
            args = list(n.args)
            rc = args[7] if len(args) > 7 else n.kwargs.get("return_complex")
            if rc is not True:
                return 0
            win = args[4] if len(args) > 4 else n.kwargs.get("window")
            if win is not None and not isinstance(win, fx.Node):
                return 0

    try:
        _validate_complex_graph(complex_nodes)
    except _Abort:
        return 0

    names = {n.name for n in nodes}
    lock: set[str] = set()
    cmap: dict[fx.Node, tuple[fx.Node, fx.Node]] = {}
    erase: list[fx.Node] = []
    out_rename: dict[str, str] = {}

    def uniq(base: str) -> str:
        cand = base
        i = 1
        while cand in names or cand in lock:
            i += 1
            cand = f"{base}_{i}"
        lock.add(cand)
        return cand

    try:
        for node in nodes:
            tgt = _target(node)
            if tgt in _RFFT:
                _rewrite_rfft(graph, node, uniq, cmap, erase)
            elif tgt in _IRFFT:
                _rewrite_irfft(graph, node, uniq, cmap, erase, out_rename)
            elif tgt in _STFT:
                _rewrite_stft(graph, node, uniq, cmap, erase)
            elif tgt in _COMPLEX_USERS:
                arg = node.args[0] if node.args else None
                if not isinstance(arg, fx.Node) or arg not in cmap:
                    # 消费者不在我们拆出的复数链上（说明还有别的复数来源）
                    raise _Abort(f"complex consumer without mapped producer: {node.name}")
                _rewrite_consumer(graph, node, tgt, cmap, uniq, erase, out_rename)
    except _Abort:
        # 改写过程必须保持原子性：出错时不擦除任何原节点（新增节点留给 DCE 清理）
        for n in reversed(erase):
            try:
                graph.erase_node(n)
            except Exception:
                pass
        return 0

    # 擦除原复数链（消费者/生产者按逆拓扑顺序）
    for n in reversed(erase):
        try:
            if len(n.users) == 0:
                graph.erase_node(n)
        except Exception:
            pass
    if out_rename:
        try:
            import dataclasses
            specs = ep.graph_signature.output_specs
            for i, spec in enumerate(specs):
                arg = getattr(spec, "arg", None)
                nm = getattr(arg, "name", None)
                if nm in out_rename:
                    specs[i] = dataclasses.replace(spec, arg=type(arg)(name=out_rename[nm]))
        except Exception:
            pass
    return len(complex_nodes)


# ---------------------------------------------------------------------------
# FX 节点构造辅助（每次调用前 graph.inserting_before(anchor) 已设置）
# ---------------------------------------------------------------------------

def _validate_complex_graph(complex_nodes) -> None:
    """改写前完整校验参数/形状，保证不支持时在修改 FX 图之前整体放弃。"""
    for node in complex_nodes:
        tgt = _target(node)
        args = list(node.args)
        out_shape = _shape(node)
        if tgt in _RFFT:
            x = args[0] if args else node.kwargs.get("input")
            if not isinstance(x, fx.Node):
                raise _Abort("rfft input")
            xval = (x.meta or {}).get("val")
            if not isinstance(xval, torch.Tensor) or xval.is_complex():
                raise _Abort("rfft input dtype")
            x_shape = _shape(x)
            n = args[1] if len(args) > 1 else node.kwargs.get("n")
            dim = args[2] if len(args) > 2 else node.kwargs.get("dim", -1)
            norm = args[3] if len(args) > 3 else node.kwargs.get("norm")
            d = int(dim) % len(x_shape)
            n = int(n) if n is not None else int(x_shape[d])
            if n <= 0:
                raise _Abort("rfft n")
            k = n // 2 + 1
            if tuple(out_shape) != tuple(x_shape[:d] + (k,) + x_shape[d + 1:]):
                raise _Abort("rfft out shape")
            if n * k > (1 << 22):
                raise _Abort("rfft matrix too large")
            _norm_scale(norm, n, inverse=False)
        elif tgt in _IRFFT:
            src = args[0] if args else node.kwargs.get("input")
            if not isinstance(src, fx.Node):
                raise _Abort("irfft input")
            c_shape = _shape(src)
            n = args[1] if len(args) > 1 else node.kwargs.get("n")
            dim = args[2] if len(args) > 2 else node.kwargs.get("dim", -1)
            norm = args[3] if len(args) > 3 else node.kwargs.get("norm")
            d = int(dim) % len(c_shape)
            k_in = int(c_shape[d])
            n_out = int(n) if n is not None else 2 * (k_in - 1)
            if n_out <= 0:
                raise _Abort("irfft n")
            k_t = n_out // 2 + 1
            if tuple(out_shape) != tuple(c_shape[:d] + (n_out,) + c_shape[d + 1:]):
                raise _Abort("irfft out shape")
            if k_t * n_out > (1 << 22):
                raise _Abort("irfft matrix too large")
            _norm_scale(norm, n_out, inverse=True)
        elif tgt in _STFT:
            x = args[0] if args else node.kwargs.get("input")
            if not isinstance(x, fx.Node):
                raise _Abort("stft input")
            xval = (x.meta or {}).get("val")
            if not isinstance(xval, torch.Tensor) or xval.is_complex():
                raise _Abort("stft input dtype")
            n_fft = int(args[1] if len(args) > 1 else node.kwargs.get("n_fft"))
            hop = args[2] if len(args) > 2 else node.kwargs.get("hop_length")
            onesided = args[6] if len(args) > 6 else node.kwargs.get("onesided")
            if onesided is None:
                onesided = True
            hop = int(hop) if hop is not None else max(1, n_fft // 4)
            if n_fft <= 0 or hop <= 0:
                raise _Abort("stft params")
            x_shape = _shape(x)
            frames = (int(x_shape[-1]) - n_fft) // hop + 1
            if frames <= 0:
                raise _Abort("stft frames")
            k = n_fft // 2 + 1 if onesided else n_fft
            if tuple(out_shape) != tuple(x_shape[:-1] + (k, frames)):
                raise _Abort("stft out shape")
            if n_fft * k > (1 << 22):
                raise _Abort("stft matrix too large")


def _mk(graph, target, args, kwargs, base, shape, dtype=torch.float32) -> fx.Node:
    # uniq 通过闭包传入：这里用 graph 临时属性不方便，直接按 target/name 生成
    raise NotImplementedError


def _apply_rewrite_helpers(graph, uniq, anchor):
    """返回绑定到当前 graph/uniq/anchor 的构造闭包。"""
    def mk(target, args, kwargs, base, shape, dtype=torch.float32):
        nm = uniq(base)
        nn = graph.create_node("call_function", target, tuple(args), dict(kwargs), name=nm)
        nn.meta["val"] = torch.empty(tuple(int(v) for v in shape), dtype=dtype, device="meta")
        return nn

    def arange(n, base):
        return mk(torch.ops.aten.arange.start_step, (0, n, 1), {"dtype": torch.float32},
                  base, (n,))

    def full(value, base, shape=(1,)):
        return mk(torch.ops.aten.full.default, (list(shape), float(value)),
                  {"dtype": torch.float32}, base, shape)

    def reshape(x, shape, base):
        return mk(torch.ops.aten.reshape.default, (x, [int(v) for v in shape]), {},
                  base, tuple(shape))

    def transpose(x, d0, d1, base, shape):
        return mk(torch.ops.aten.transpose.int, (x, d0, d1), {}, base, shape)

    def mul(a, b, base, shape):
        return mk(torch.ops.aten.mul.Tensor, (a, b), {}, base, shape)

    def add(a, b, base, shape):
        return mk(torch.ops.aten.add.Tensor, (a, b), {}, base, shape)

    def sub(a, b, base, shape):
        return mk(torch.ops.aten.sub.Tensor, (a, b), {}, base, shape)

    def neg(a, base, shape):
        return mk(torch.ops.aten.neg.default, (a,), {}, base, shape)

    def clip01(a, base, shape):
        return mk(torch.ops.aten.clamp.default, (a, 0.0, 1.0), {}, base, shape)

    def mm_last(x, w, rows, cols, base, out_shape):
        """x[..., rows] @ w[rows, cols] -> [..., cols]。"""
        lead = _prod(tuple(int(v) for v in x.meta["val"].shape[:-1]))
        x2 = reshape(x, (lead, rows), base + "_r")
        y2 = mk(torch.ops.aten.mm.default, (x2, w), {}, base + "_mm", (lead, cols))
        return reshape(y2, tuple(int(v) for v in out_shape), base)

    return dict(mk=mk, arange=arange, full=full, reshape=reshape,
                transpose=transpose, mul=mul, add=add, sub=sub, neg=neg,
                clip01=clip01, mm_last=mm_last)


def _shape(node) -> tuple:
    val = (node.meta or {}).get("val")
    if val is None:
        raise _Abort(f"missing meta val for {node.name}")
    return tuple(int(v) for v in val.shape)


def _trig_matrix(h, kind, rows, cols, denom, tag, scale=1.0):
    """cos/sin(2π * i * j / denom) 矩阵 [rows, cols]。"""
    idx_r = h["arange"](rows, f"{kind}_{tag}_r_idx")
    idx_c = h["arange"](cols, f"{kind}_{tag}_c_idx")
    col = h["mk"](torch.ops.aten.unsqueeze.default, (idx_r, 1), {},
                  f"{kind}_{tag}_col", (rows, 1))
    row = h["mk"](torch.ops.aten.unsqueeze.default, (idx_c, 0), {},
                  f"{kind}_{tag}_row", (1, cols))
    prod = h["mul"](col, row, f"{kind}_{tag}_prod", (rows, cols))
    ang_scale = h["full"](2.0 * math.pi / float(denom), f"{kind}_{tag}_ang_scale")
    angle = h["mul"](prod, ang_scale, f"{kind}_{tag}_angle", (rows, cols))
    target = torch.ops.aten.cos.default if kind == "cos" else torch.ops.aten.sin.default
    mat = h["mk"](target, (angle,), {}, f"{kind}_{tag}", (rows, cols))
    if scale != 1.0:
        sc = h["full"](scale, f"{kind}_{tag}_sc")
        mat = h["mul"](mat, sc, f"{kind}_{tag}_scaled", (rows, cols))
    return mat


def _prep_last(h, x, dim, x_shape, tag):
    """把 dim 挪到末轴；返回 (x_last, lead_shape, old_dim_len)。"""
    rank = len(x_shape)
    d = dim % rank
    last_shape = tuple(x_shape[:d] + x_shape[d + 1:] + (x_shape[d],))
    if d != rank - 1:
        x = h["transpose"](x, d, -1, f"{tag}_to_last", last_shape)
    return x, d


def _restore_dim(h, x, d, rank, out_shape, tag):
    if d != rank - 1:
        x = h["transpose"](x, d, -1, f"{tag}_from_last", out_shape)
    return x


def _resize_last(h, x, cur, target, tag, shape_lead):
    """沿末轴裁剪/零补齐到 target；x 的 meta shape 为 shape_lead + (cur,)。"""
    if cur == target:
        return x
    if cur > target:
        out_shape = tuple(shape_lead) + (target,)
        return h["mk"](torch.ops.aten.slice.Tensor, (x, -1, 0, target, 1), {},
                       f"{tag}_trim", out_shape)
    out_shape = tuple(shape_lead) + (target,)
    return h["mk"](torch.ops.aten.constant_pad_nd.default, (x, [0, target - cur], 0.0), {},
                   f"{tag}_pad", out_shape)


def _scale_node(h, x, scale, tag, shape):
    if scale == 1.0:
        return x
    sc = h["full"](scale, f"{tag}_sc")
    return h["mul"](x, sc, f"{tag}_scaled", shape)


def _dft_pair(h, x_last, n_rows, k_cols, tag, scale=1.0):
    """实数输入 x[..., n_rows] 的 DFT 前半/全谱实数对 (re, im)[..., k_cols]。"""
    lead = tuple(int(v) for v in x_last.meta["val"].shape[:-1])
    out_shape = lead + (k_cols,)
    cos_m = _trig_matrix(h, "cos", n_rows, k_cols, n_rows, f"{tag}_cos")
    sin_m = _trig_matrix(h, "sin", n_rows, k_cols, n_rows, f"{tag}_sin")
    re = h["mm_last"](x_last, cos_m, n_rows, k_cols, f"{tag}_re", out_shape)
    im_neg = h["mm_last"](x_last, sin_m, n_rows, k_cols, f"{tag}_imraw", out_shape)
    im = h["neg"](im_neg, f"{tag}_im", out_shape)
    re = _scale_node(h, re, scale, f"{tag}_re", out_shape)
    im = _scale_node(h, im, scale, f"{tag}_im", out_shape)
    return re, im


def _norm_scale(norm, n: int, inverse: bool = False) -> float:
    if norm in (None, "backward"):
        return 1.0 / float(n) if inverse else 1.0
    if norm == "forward":
        return 1.0 if inverse else 1.0 / float(n)
    if norm == "ortho":
        return 1.0 / math.sqrt(float(n))
    raise _Abort(f"unsupported fft norm: {norm!r}")


def _rewrite_rfft(graph, node, uniq, cmap, erase):
    args = list(node.args)
    x = args[0] if args else node.kwargs.get("input")
    if not isinstance(x, fx.Node):
        raise _Abort("rfft input not node")
    n = args[1] if len(args) > 1 else node.kwargs.get("n")
    dim = args[2] if len(args) > 2 else node.kwargs.get("dim", -1)
    norm = args[3] if len(args) > 3 else node.kwargs.get("norm")
    x_shape = _shape(x)
    rank = len(x_shape)
    d = int(dim) % rank
    n = int(n) if n is not None else int(x_shape[d])
    if n <= 0:
        raise _Abort("rfft n<=0")
    k = n // 2 + 1
    out_shape = _shape(node)
    if tuple(out_shape) != tuple(x_shape[:d] + (k,) + x_shape[d + 1:]):
        raise _Abort("rfft shape mismatch")
    scale = _norm_scale(norm, n, inverse=False)
    h = _apply_rewrite_helpers(graph, uniq, node)
    with graph.inserting_before(node):
        x_last, d = _prep_last(h, x, d, x_shape, f"rfft_{node.name}")
        lead = tuple(int(v) for v in x_last.meta["val"].shape[:-1])
        x_last = _resize_last(h, x_last, int(x_shape[d]), n, f"rfft_{node.name}", lead)
        re, im = _dft_pair(h, x_last, n, k, f"rfft_{node.name}", scale)
        if d != rank - 1:
            re = _restore_dim(h, re, d, rank, out_shape, f"rfft_{node.name}_re")
            im = _restore_dim(h, im, d, rank, out_shape, f"rfft_{node.name}_im")
        # d == rank-1 时 (re, im) 的 meta shape 已等于 out_shape
    cmap[node] = (re, im)
    erase.append(node)


def _rewrite_irfft(graph, node, uniq, cmap, erase, out_rename):
    args = list(node.args)
    src = args[0] if args else node.kwargs.get("input")
    if not isinstance(src, fx.Node) or src not in cmap:
        raise _Abort("irfft input not complex pair")
    n = args[1] if len(args) > 1 else node.kwargs.get("n")
    dim = args[2] if len(args) > 2 else node.kwargs.get("dim", -1)
    norm = args[3] if len(args) > 3 else node.kwargs.get("norm")
    c_shape = _shape(src)
    rank = len(c_shape)
    d = int(dim) % rank
    k_in = int(c_shape[d])
    n_out = int(n) if n is not None else 2 * (k_in - 1)
    if n_out <= 0:
        raise _Abort("irfft n<=0")
    k_t = n_out // 2 + 1
    out_shape = _shape(node)
    if tuple(out_shape) != tuple(c_shape[:d] + (n_out,) + c_shape[d + 1:]):
        raise _Abort("irfft shape mismatch")
    scale = _norm_scale(norm, n_out, inverse=True)
    re_src, im_src = cmap[src]
    h = _apply_rewrite_helpers(graph, uniq, node)
    tag = f"irfft_{node.name}"
    with graph.inserting_before(node):
        re_last, d = _prep_last(h, re_src, d, c_shape, tag + "_re")
        im_last = _prep_last(h, im_src, d, c_shape, tag + "_im")[0]
        lead = tuple(int(v) for v in re_last.meta["val"].shape[:-1])
        re_last = _resize_last(h, re_last, k_in, k_t, tag + "_re", lead)
        im_last = _resize_last(h, im_last, k_in, k_t, tag + "_im", lead)
        # Hermitian 权重：k=0 与（N 偶数时）k=N/2 只算一次，其余 k 成对 ×2
        k_idx = h["arange"](k_t, tag + "_kidx")
        one = h["full"](1.0, tag + "_one")
        zero_w = h["clip01"](h["sub"](one, k_idx, tag + "_1mk", (k_t,)), tag + "_w0", (k_t,))
        w = h["sub"](h["full"](2.0, tag + "_two"), zero_w, tag + "_w1", (k_t,))
        if n_out % 2 == 0:
            half = h["full"](float(n_out // 2), tag + "_half")
            dd = h["sub"](k_idx, half, tag + "_dk", (k_t,))
            sq = h["mk"](torch.ops.aten.pow.Tensor_Scalar, (dd, 2.0), {}, tag + "_dk2", (k_t,))
            nyq = h["clip01"](h["sub"](one, sq, tag + "_1md2", (k_t,)), tag + "_wn", (k_t,))
            w = h["sub"](w, nyq, tag + "_w2", (k_t,))
        w_col = h["mk"](torch.ops.aten.unsqueeze.default, (w, 1), {}, tag + "_wcol", (k_t, 1))
        cos_m = _trig_matrix(h, "cos", k_t, n_out, n_out, tag + "_cos")
        sin_m = _trig_matrix(h, "sin", k_t, n_out, n_out, tag + "_sin")
        A = h["mul"](cos_m, w_col, tag + "_A", (k_t, n_out))
        neg_w = h["neg"](w_col, tag + "_negw", (k_t, 1))
        B = h["mul"](sin_m, neg_w, tag + "_B", (k_t, n_out))
        lead_out = tuple(int(v) for v in re_last.meta["val"].shape[:-1]) + (n_out,)
        y1 = h["mm_last"](re_last, A, k_t, n_out, tag + "_yr", lead_out)
        y2 = h["mm_last"](im_last, B, k_t, n_out, tag + "_yi", lead_out)
        y = h["add"](y1, y2, tag + "_sum", lead_out)
        y = _scale_node(h, y, scale, tag + "_scaled", lead_out)
        if d != rank - 1:
            y = _restore_dim(h, y, d, rank, out_shape, tag + "_out")
    node.replace_all_uses_with(y)
    out_rename[node.name] = y.name
    erase.append(node)


def _rewrite_stft(graph, node, uniq, cmap, erase):
    args = list(node.args)
    x = args[0] if args else node.kwargs.get("input")
    if not isinstance(x, fx.Node):
        raise _Abort("stft input not node")
    n_fft = int(args[1] if len(args) > 1 else node.kwargs.get("n_fft"))
    hop = args[2] if len(args) > 2 else node.kwargs.get("hop_length")
    win_len = args[3] if len(args) > 3 else node.kwargs.get("win_length")
    window = args[4] if len(args) > 4 else node.kwargs.get("window")
    normalized = bool(args[5] if len(args) > 5 else node.kwargs.get("normalized", False))
    onesided = args[6] if len(args) > 6 else node.kwargs.get("onesided")
    if onesided is None:
        onesided = True
    hop = int(hop) if hop is not None else max(1, n_fft // 4)
    if win_len is None:
        win_len = n_fft
    win_len = int(win_len)
    if n_fft <= 0 or hop <= 0:
        raise _Abort("stft invalid n_fft/hop")
    if window is not None and not isinstance(window, fx.Node):
        raise _Abort("stft window is not node")
    if window is not None:
        wshape = _shape(window)
        if len(wshape) != 1 or wshape[0] != win_len:
            raise _Abort("stft window shape mismatch")
    x_shape = _shape(x)
    t_len = int(x_shape[-1])
    frames = (t_len - n_fft) // hop + 1
    if frames <= 0:
        raise _Abort("stft input shorter than n_fft")
    k = n_fft // 2 + 1 if onesided else n_fft
    out_shape = _shape(node)
    expected = tuple(x_shape[:-1]) + (k, frames)
    if tuple(out_shape) != expected:
        raise _Abort(f"stft shape mismatch {out_shape} vs {expected}")
    scale = 1.0 / math.sqrt(float(n_fft)) if normalized else 1.0
    h = _apply_rewrite_helpers(graph, uniq, node)
    tag = f"stft_{node.name}"
    with graph.inserting_before(node):
        frames_node = h["mk"](torch.ops.aten.unfold.default, (x, -1, n_fft, hop), {},
                              tag + "_unfold", tuple(x_shape[:-1]) + (frames, n_fft))
        if window is not None:
            win = window
            if win_len != n_fft:
                left = (n_fft - win_len) // 2
                right = n_fft - win_len - left
                win = h["mk"](torch.ops.aten.constant_pad_nd.default,
                              (win, [left, right], 0.0), {}, tag + "_winpad", (n_fft,))
            frames_node = h["mul"](frames_node, win, tag + "_winmul",
                                   tuple(x_shape[:-1]) + (frames, n_fft))
        re, im = _dft_pair(h, frames_node, n_fft, k, tag, scale)
        # (..., frames, k) -> (..., k, frames)
        t_shape = tuple(x_shape[:-1]) + (k, frames)
        re_t = h["transpose"](re, -1, -2, tag + "_re_t", out_shape)
        im_t = h["transpose"](im, -1, -2, tag + "_im_t", out_shape)
    cmap[node] = (re_t, im_t)
    erase.append(node)


def _rewrite_consumer(graph, node, tgt, cmap, uniq, erase, out_rename):
    re, im = cmap[node.args[0]]
    shape = _shape(node)
    tag = f"cplx_{node.name}"
    with graph.inserting_before(node):
        if tgt in ("aten.real.default", "aten.real"):
            node.replace_all_uses_with(re)
            out_rename[node.name] = re.name
        elif tgt in ("aten.imag.default", "aten.imag"):
            node.replace_all_uses_with(im)
            out_rename[node.name] = im.name
        elif tgt in ("aten.abs.default", "aten.abs"):
            h = _apply_rewrite_helpers(graph, uniq, node)
            sq = h["mul"](re, re, tag + "_rr", shape)
            si = h["mul"](im, im, tag + "_ii", shape)
            ss = h["add"](sq, si, tag + "_sum", shape)
            repl = h["mk"](torch.ops.aten.sqrt.default, (ss,), {}, tag + "_abs", shape)
            node.replace_all_uses_with(repl)
            out_rename[node.name] = repl.name
        elif tgt in ("aten.conj.default", "aten.conj", "aten._conj.default", "aten._conj"):
            h = _apply_rewrite_helpers(graph, uniq, node)
            neg_im = h["neg"](im, tag + "_negim", shape)
            cmap[node] = (re, neg_im)
            # 复数 conj 的输出只喂给安全生产者；清空原用引用由接收者改写时忽略
        elif tgt in ("aten.view_as_real.default", "aten.view_as_real"):
            h = _apply_rewrite_helpers(graph, uniq, node)
            repl = h["mk"](torch.ops.aten.stack.default, ([re, im], -1), {},
                           tag + "_real", shape)
            node.replace_all_uses_with(repl)
            out_rename[node.name] = repl.name
        else:
            raise _Abort(f"unsupported complex consumer {tgt}")
    if tgt not in ("aten.conj.default", "aten.conj", "aten._conj.default", "aten._conj"):
        erase.append(node)
    else:
        erase.append(node)