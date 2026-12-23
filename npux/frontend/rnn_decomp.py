"""Z24：``aten.lstm.input`` / ``aten.gru.input`` 的通用导出期分解。

``torch.export`` 会把 ``nn.LSTM`` / ``nn.GRU``（eval、无 dropout）保留成单个
``aten.lstm.input`` / ``aten.gru.input`` 节点，NPUX 的 ATen 注册表没有也无法
直接降成单个 IR 算子。这里在 ``ep.run_decompositions`` 阶段用纯 PyTorch 张量
运算按时间步展开（支持任意层数、双向、有无 bias、``batch_first`` 两种布局、
任意静态序列长度/批量/隐藏维），只生成现有 IR 已覆盖的
``linear/select/slice/sigmoid/tanh/mul/add/sub/transpose/stack/cat`` 等 ATen
节点，从而走已有通用 lowering，而不是为 RNN 增加模型专属分支或固定 shape 桶。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _rnn_static_dims(x) -> tuple[int, int, int]:
    shape = getattr(x, "shape", ())
    dims = []
    for d in shape:
        if not isinstance(d, int):
            raise NotImplementedError(f"RNN 分解仅支持静态形状，收到 {shape}")
        dims.append(d)
    if len(dims) != 3:
        raise NotImplementedError(f"RNN 输入应为 3D，收到 {shape}")
    return dims[0], dims[1], dims[2]


def _decompose_lstm(
    input,
    hx,
    params,
    has_biases,
    num_layers,
    dropout,
    train,
    bidirectional,
    batch_first,
):
    if train:
        raise NotImplementedError("LSTM 分解只支持推理模式 train=False")
    num_layers = int(num_layers)
    num_dirs = 2 if bidirectional else 1
    x = input.transpose(0, 1) if batch_first else input
    seq_len, batch, _ = _rnn_static_dims(x)
    h_prev_all, c_prev_all = hx
    stride = 4 if has_biases else 2
    p = 0
    layer_in = x
    h_outs: list = []
    c_outs: list = []
    for layer in range(num_layers):
        dir_outs: list = []
        for d in range(num_dirs):
            w_ih = params[p]
            w_hh = params[p + 1]
            if has_biases:
                b_ih, b_hh = params[p + 2], params[p + 3]
            else:
                b_ih = b_hh = None
            p += stride
            idx = layer * num_dirs + d
            h = h_prev_all[idx]
            c = c_prev_all[idx]
            out_list: list = []
            rng = range(seq_len) if d == 0 else range(seq_len - 1, -1, -1)
            hidden = int(w_ih.shape[0]) // 4
            for t in rng:
                xt = layer_in.select(0, t)
                gates = F.linear(xt, w_ih, b_ih) + F.linear(h, w_hh, b_hh)
                i = torch.sigmoid(gates[:, :hidden])
                f = torch.sigmoid(gates[:, hidden:2 * hidden])
                g = torch.tanh(gates[:, 2 * hidden:3 * hidden])
                o = torch.sigmoid(gates[:, 3 * hidden:])
                c = f * c + i * g
                h = o * torch.tanh(c)
                out_list.append(h)
            if d == 1:
                out_list = out_list[::-1]
            dir_outs.append(torch.stack(out_list, dim=0))
            h_outs.append(h)
            c_outs.append(c)
        layer_in = torch.cat(dir_outs, dim=-1) if num_dirs == 2 else dir_outs[0]
    if batch_first:
        layer_in = layer_in.transpose(0, 1)
    return layer_in, torch.stack(h_outs, dim=0), torch.stack(c_outs, dim=0)


def _decompose_gru(
    input,
    hx,
    params,
    has_biases,
    num_layers,
    dropout,
    train,
    bidirectional,
    batch_first,
):
    if train:
        raise NotImplementedError("GRU 分解只支持推理模式 train=False")
    num_layers = int(num_layers)
    num_dirs = 2 if bidirectional else 1
    x = input.transpose(0, 1) if batch_first else input
    seq_len, batch, _ = _rnn_static_dims(x)
    h_prev_all = hx
    stride = 4 if has_biases else 2
    p = 0
    layer_in = x
    h_outs: list = []
    for layer in range(num_layers):
        dir_outs: list = []
        for d in range(num_dirs):
            w_ih = params[p]
            w_hh = params[p + 1]
            if has_biases:
                b_ih, b_hh = params[p + 2], params[p + 3]
            else:
                b_ih = b_hh = None
            p += stride
            idx = layer * num_dirs + d
            h = h_prev_all[idx]
            out_list: list = []
            rng = range(seq_len) if d == 0 else range(seq_len - 1, -1, -1)
            hidden = int(w_ih.shape[0]) // 3
            for t in rng:
                xt = layer_in.select(0, t)
                gi = F.linear(xt, w_ih, b_ih)
                gh = F.linear(h, w_hh, b_hh)
                ir, iz, in_ = gi[:, :hidden], gi[:, hidden:2 * hidden], gi[:, 2 * hidden:]
                hr, hz, hn = gh[:, :hidden], gh[:, hidden:2 * hidden], gh[:, 2 * hidden:]
                r = torch.sigmoid(ir + hr)
                z = torch.sigmoid(iz + hz)
                n = torch.tanh(in_ + r * hn)
                h = (1.0 - z) * n + z * h
                out_list.append(h)
            if d == 1:
                out_list = out_list[::-1]
            dir_outs.append(torch.stack(out_list, dim=0))
            h_outs.append(h)
        layer_in = torch.cat(dir_outs, dim=-1) if num_dirs == 2 else dir_outs[0]
    if batch_first:
        layer_in = layer_in.transpose(0, 1)
    return layer_in, torch.stack(h_outs, dim=0)


def _has_target(ep, needles: tuple[str, ...]) -> bool:
    try:
        graph = ep.graph
    except Exception:
        return False
    for node in graph.nodes:
        tgt = str(getattr(node, "target", ""))
        if any(n in tgt for n in needles):
            return True
    return False


def apply_rnn_decomposition(ep):
    """对导出图中的 LSTM/GRU 节点做通用时间步分解；返回新的 ExportedProgram。"""
    if not (_has_target(ep, ("lstm",)) or _has_target(ep, ("gru",))):
        return ep
    table = {}
    try:
        if hasattr(torch.ops.aten, "lstm") and hasattr(torch.ops.aten.lstm, "input"):
            table[torch.ops.aten.lstm.input] = _decompose_lstm
        if hasattr(torch.ops.aten, "gru") and hasattr(torch.ops.aten.gru, "input"):
            table[torch.ops.aten.gru.input] = _decompose_gru
        if not table:
            return ep
        return ep.run_decompositions(decomp_table=table)
    except Exception:
        return ep