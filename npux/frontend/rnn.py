"""LSTM / GRU 分解：vpux 没有原生循环层，按语义拆成 MatMul + 激活 + 逐元素。

支持范围（够覆盖真实导出里的绝大多数用法）：
  · direction=forward / bidirectional（bidirectional 是正反两遍再拼）
  · 单层、layout=0、静态 seq
  · 无 sequence_lens、无 peepholes
不支持的一律显式报错，绝不给错值。

ONNX 门顺序：LSTM 是 i,o,f,c；GRU 是 z,r,h —— 顺序抄错会静默给错值。
"""
from __future__ import annotations

import numpy as np

from ..ir import Op


class RnnRewriteError(RuntimeError):
    pass


def _c(prefix, tag, arr, weights, new_shapes):
    """登记常量。整数常量（Reshape pattern / Unsqueeze axes）必须保住整数 dtype，
    一刀切成 float32 会让 vpux 报 "PartialShape pattern must be an integral number"。
    """
    name = f"{prefix}/{tag}"
    arr = np.asarray(arr)
    if arr.dtype.kind == "f":
        arr = arr.astype(np.float32)
    weights[name] = arr
    new_shapes[name] = tuple(arr.shape)
    return name


def _op(ops, prefix, tag, typ, ins, outs, attrs=None):
    ops.append(Op(type=typ, name=f"{prefix}/{tag}", inputs=list(ins),
                  outputs=list(outs), attrs=dict(attrs or {})))


def _shape3(shape_of, name):
    s = tuple(shape_of(name))
    if len(s) != 3:
        raise RnnRewriteError(f"{name} 应是 (seq,batch,input)，实际 {s}")
    return s


def _run_direction(p, tag, x2d, batch, inp, H, G, wt, rt, bias, h0, c0,
                   weights, new_shapes, ops):
    """跑一个方向，返回 (按处理顺序的 h 列表, 最后 h, 最后 c)。"""
    h = h0 if h0 else _c(p, f"{tag}/h_init", np.zeros((batch, H), np.float32), weights, new_shapes)
    c = c0 if c0 else (_c(p, f"{tag}/c_init", np.zeros((batch, H), np.float32), weights, new_shapes)
                       if G == 4 else None)

    hs = []
    for t, xt in enumerate(x2d):
        mm1 = f"{p}/{tag}/mm_x{t}"
        _op(ops, p, f"{tag}/mmx{t}", "MatMul", [xt, wt], [mm1])
        mm2 = f"{p}/{tag}/mm_h{t}"
        _op(ops, p, f"{tag}/mmh{t}", "MatMul", [h, rt], [mm2])
        a1 = f"{p}/{tag}/a1_{t}"
        _op(ops, p, f"{tag}/a1_{t}", "Add", [mm1, mm2], [a1])
        z = f"{p}/{tag}/z{t}"
        _op(ops, p, f"{tag}/zadd{t}", "Add", [a1, bias], [z])
        new_shapes[z] = (batch, G * H)

        gates = [f"{p}/{tag}/g{t}_{k}" for k in range(G)]
        _op(ops, p, f"{tag}/splitg{t}", "Split", [z], gates, {"axis": 1})
        for gname in gates:
            new_shapes[gname] = (batch, H)

        if G == 4:
            gi, go, gf, gc = gates
            for src, dst, act in ((gi, "sig_i", "Sigmoid"), (go, "sig_o", "Sigmoid"),
                                  (gf, "sig_f", "Sigmoid"), (gc, "tanh_c", "Tanh")):
                out = f"{p}/{tag}/{dst}{t}"
                _op(ops, p, f"{tag}/{dst}{t}", act, [src], [out])
                new_shapes[out] = (batch, H)
            c1 = f"{p}/{tag}/c_t{t}"
            m1 = f"{p}/{tag}/c_f{t}"
            m2 = f"{p}/{tag}/c_i{t}"
            _op(ops, p, f"{tag}/cf{t}", "Mul", [f"{p}/{tag}/sig_f{t}", c], [m1])
            _op(ops, p, f"{tag}/ci{t}", "Mul", [f"{p}/{tag}/sig_i{t}", f"{p}/{tag}/tanh_c{t}"], [m2])
            _op(ops, p, f"{tag}/cadd{t}", "Add", [m1, m2], [c1])
            th = f"{p}/{tag}/tanh_h{t}"
            _op(ops, p, f"{tag}/tanhh{t}", "Tanh", [c1], [th])
            h1 = f"{p}/{tag}/h_t{t}"
            _op(ops, p, f"{tag}/hmul{t}", "Mul", [f"{p}/{tag}/sig_o{t}", th], [h1])
            for name in (c1, th, h1):
                new_shapes[name] = (batch, H)
            c, h = c1, h1
        else:
            gz, gr, gn = gates
            g_out = f"{p}/{tag}/sig_z{t}"
            _op(ops, p, f"{tag}/sigz{t}", "Sigmoid", [gz], [g_out])
            r_out = f"{p}/{tag}/sig_r{t}"
            _op(ops, p, f"{tag}/sigr{t}", "Sigmoid", [gr], [r_out])
            for name in (g_out, r_out):
                new_shapes[name] = (batch, H)
            # n = tanh(xWn + Wbn + r*(hRn + Rbn))；linear_before_reset=0 路径
            rhn = f"{p}/{tag}/r_hn{t}"
            _op(ops, p, f"{tag}/rhn{t}", "Mul", [r_out, gn], [rhn])
            nh = f"{p}/{tag}/n_tanh{t}"
            _op(ops, p, f"{tag}/nt{t}", "Tanh", [rhn], [nh])
            omz = f"{p}/{tag}/omz{t}"
            ones = _c(p, f"{tag}/ones{t}", np.ones((1, H), np.float32), weights, new_shapes)
            _op(ops, p, f"{tag}/omzop{t}", "Sub", [ones, g_out], [omz])
            a = f"{p}/{tag}/n_a{t}"
            _op(ops, p, f"{tag}/na{t}", "Mul", [omz, nh], [a])
            b = f"{p}/{tag}/h_b{t}"
            _op(ops, p, f"{tag}/hb{t}", "Mul", [g_out, h], [b])
            h1 = f"{p}/{tag}/h_t{t}"
            _op(ops, p, f"{tag}/hadd{t}", "Add", [a, b], [h1])
            for name in (nh, omz, a, b, h1):
                new_shapes[name] = (batch, H)
            h = h1

        new_shapes[h] = (batch, H)
        hs.append(h)

    return hs, h, c


def _stack_time(p, tag, hs, batch, H, weights, new_shapes, ops, y_name=None):
    """把 (batch,H) 的时间步列表堆成 (seq,1,batch,H)。"""
    ys = []
    for t, hn in enumerate(hs):
        r1 = f"{p}/{tag}/y_r{t}"
        pat = _c(p, f"{tag}/shape_y{t}", np.array([1, batch, H], np.int64), weights, new_shapes)
        _op(ops, p, f"{tag}/yr{t}", "Reshape", [hn, pat], [r1])
        y1 = f"{p}/{tag}/y_u{t}"
        ax = _c(p, f"{tag}/axes_y{t}", np.array([0], np.int64), weights, new_shapes)
        _op(ops, p, f"{tag}/yu{t}", "Unsqueeze", [r1, ax], [y1])
        new_shapes[y1] = (1, 1, batch, H)
        ys.append(y1)
    y = y_name or f"{p}/{tag}/Y"
    _op(ops, p, f"{tag}/concat_y", "Concat", ys, [y], {"axis": 0})
    new_shapes[y] = (len(hs), 1, batch, H)
    return y


def decompose_rnn(op, shape_of, weights, new_shapes):
    """返回 (算子列表, 形状表)。weights / new_shapes 就地补常量。"""
    direction = str(op.attrs.get("direction", "forward"))
    if direction not in ("forward", "bidirectional"):
        raise RnnRewriteError(f"{op.type} 不支持 direction={direction}（{op.name}）")
    if int(op.attrs.get("layout", 0)) != 0:
        raise RnnRewriteError(f"{op.type} 只支持 layout=0（{op.name}）")
    if len(op.inputs) > 4 and op.inputs[4]:
        raise RnnRewriteError(f"{op.type} 的 sequence_lens 暂不支持（{op.name}）")

    x, w_name, r_name = op.inputs[0], op.inputs[1], op.inputs[2]
    b_name = op.inputs[3] if len(op.inputs) > 3 and op.inputs[3] else None
    h0_name = op.inputs[5] if len(op.inputs) > 5 and op.inputs[5] else None
    c0_name = op.inputs[6] if len(op.inputs) > 6 and op.inputs[6] else None

    seq, batch, inp = _shape3(shape_of, x)
    H = int(op.attrs.get("hidden_size", 0))
    if H <= 0:
        raise RnnRewriteError(f"{op.type} 缺 hidden_size（{op.name}）")
    G = 4 if op.type == "LSTM" else 3
    if op.type == "GRU" and int(op.attrs.get("linear_before_reset", 0)):
        raise RnnRewriteError("GRU linear_before_reset=1 暂不支持")

    w = np.asarray(weights[w_name], dtype=np.float32)
    r = np.asarray(weights[r_name], dtype=np.float32)
    ndir = 2 if direction == "bidirectional" else 1
    want_w = (ndir, G * H, inp)
    if w.shape != want_w or r.shape != (ndir, G * H, H):
        raise RnnRewriteError(f"{op.type} 权重形状不对：W{w.shape} R{r.shape}，期望 {want_w}")

    p = op.name
    ops: list[Op] = []

    # 时间维展开 + 每步压成 (batch, inp)
    xs = [f"{p}/x_t{t}" for t in range(seq)]
    _op(ops, p, "split_x", "Split", [x], xs, {"axis": 0})
    x2d = []
    for t in range(seq):
        new_shapes[xs[t]] = (1, batch, inp)
        n = f"{p}/x2d{t}"
        pat = _c(p, f"shape_x{t}", np.array([batch, inp], np.int64), weights, new_shapes)
        _op(ops, p, f"reshape_x{t}", "Reshape", [xs[t], pat], [n])
        new_shapes[n] = (batch, inp)
        x2d.append(n)

    def dir_bias(di):
        if not b_name:
            return _c(p, f"bias{di}", np.zeros((1, G * H), np.float32), weights, new_shapes)
        b = np.asarray(weights[b_name], dtype=np.float32).reshape(ndir, 2 * G * H)
        return _c(p, f"bias{di}", (b[di, :G * H] + b[di, G * H:]).reshape(1, G * H),
                  weights, new_shapes)

    def dir_h0(di, tag):
        if not h0_name:
            return None
        hh = np.asarray(weights[h0_name], dtype=np.float32).reshape(ndir, batch, H)
        return _c(p, f"{tag}/h0_in", hh[di], weights, new_shapes)

    def dir_c0(di, tag):
        if not c0_name or G != 4:
            return None
        cc = np.asarray(weights[c0_name], dtype=np.float32).reshape(ndir, batch, H)
        return _c(p, f"{tag}/c0_in", cc[di], weights, new_shapes)

    # ---- 正向 ----
    wt = _c(p, "Wt0", w[0].T.copy(), weights, new_shapes)
    rt = _c(p, "Rt0", r[0].T.copy(), weights, new_shapes)
    names = list(op.outputs)
    hs_f, h_f, c_f = _run_direction(p, "fwd", x2d, batch, inp, H, G, wt, rt, dir_bias(0),
                                    dir_h0(0, "fwd"), dir_c0(0, "fwd"), weights, new_shapes, ops)
    y_f = _stack_time(p, "fwd", hs_f, batch, H, weights, new_shapes, ops,
                      y_name=None if ndir == 2 else (names[0] if names else None))

    h_b = c_b = y_b = None
    if ndir == 2:
        wt2 = _c(p, "Wt1", w[1].T.copy(), weights, new_shapes)
        rt2 = _c(p, "Rt1", r[1].T.copy(), weights, new_shapes)
        hs_r, h_b, c_b = _run_direction(p, "bwd", list(reversed(x2d)), batch, inp, H, G, wt2, rt2,
                                        dir_bias(1), dir_h0(1, "bwd"), dir_c0(1, "bwd"),
                                        weights, new_shapes, ops)
        y_b = _stack_time(p, "bwd", list(reversed(hs_r)), batch, H, weights, new_shapes, ops)

    out_shapes = {}

    if names and names[0]:
        if ndir == 2:
            _op(ops, p, "concat_dirs", "Concat", [y_f, y_b], [names[0]], {"axis": 1})
        new_shapes[names[0]] = (seq, ndir, batch, H)
        out_shapes[names[0]] = (seq, ndir, batch, H)

    if len(names) > 1 and names[1]:
        pat = _c(p, "shape_yh", np.array([1, batch, H], np.int64), weights, new_shapes)
        rh_f = f"{p}/Yh_f" if ndir == 2 else names[1]
        _op(ops, p, "reshape_yh_f", "Reshape", [h_f, pat], [rh_f])
        new_shapes[rh_f] = (1, batch, H)
        if ndir == 2:
            pat2 = _c(p, "shape_yh2", np.array([1, batch, H], np.int64), weights, new_shapes)
            rh_b = f"{p}/Yh_b"
            _op(ops, p, "reshape_yh_b", "Reshape", [h_b, pat2], [rh_b])
            new_shapes[rh_b] = (1, batch, H)
            _op(ops, p, "concat_yh", "Concat", [rh_f, rh_b], [names[1]], {"axis": 0})
        new_shapes[names[1]] = (ndir, batch, H)
        out_shapes[names[1]] = (ndir, batch, H)

    if len(names) > 2 and names[2]:
        pat = _c(p, "shape_yc", np.array([1, batch, H], np.int64), weights, new_shapes)
        rc_f = f"{p}/Yc_f" if ndir == 2 else names[2]
        _op(ops, p, "reshape_yc_f", "Reshape", [c_f, pat], [rc_f])
        new_shapes[rc_f] = (1, batch, H)
        if ndir == 2:
            pat2 = _c(p, "shape_yc2", np.array([1, batch, H], np.int64), weights, new_shapes)
            rc_b = f"{p}/Yc_b"
            _op(ops, p, "reshape_yc_b", "Reshape", [c_b, pat2], [rc_b])
            new_shapes[rc_b] = (1, batch, H)
            _op(ops, p, "concat_yc", "Concat", [rc_f, rc_b], [names[2]], {"axis": 0})
        new_shapes[names[2]] = (ndir, batch, H)
        out_shapes[names[2]] = (ndir, batch, H)

    new_shapes.update(out_shapes)
    return ops, new_shapes
