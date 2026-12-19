"""X39：FNet 2D 实数 FFT 的实数矩阵乘改写。

FNet 的 Fourier 层默认路径是 ``torch.fft.fftn(x, dim=(1, 2)).real``，
导出图里留下 ``aten.fft_fftn.default`` + ``aten.real.default``。NPUX 的 IR 与
vpux 后端不支持复数 dtype / FFT 算子，这两个节点会把每层 Fourier 层切成 CPU
回退段。

对实数输入 ``x[B, L, H]``，2D DFT 的实部可写成实数矩阵乘：

    Re(DFT2D(x))[b,u,v] =
        sum_{j,k} x[b,j,k] * (C_L[j,u] * C_H[k,v] - S_L[j,u] * S_H[k,v])

其中 ``C_N[a,b] = cos(2π a b / N)``、``S_N[a,b] = sin(2π a b / N)``。
该式只需普通实数 matmul，且小尺寸矩阵可由 ``arange → mul → cos/sin`` 构造，
随后由 X25 的 ``trig_fold`` 静态折成常量权重；大尺寸 FNet 表（如 512×768）
也能在 X39 放宽上限后折叠。因此在导出后、lowering 前把该 pattern 原地替换为
两路「右乘隐藏维矩阵 + 左乘序列维矩阵」再相减即可，无需复数 IR。
"""

from __future__ import annotations

import math

import torch
import torch.fx as fx


def _target(node) -> str:
    return str(getattr(node, "target", ""))


def apply_fnet_fourier_rewrite(ep) -> int:
    """原地改写导出图中的 FNet ``fft_fftn().real``；返回改写个数。"""
    try:
        graph = ep.graph
    except Exception:
        return 0
    if graph is None:
        return 0
    rewritten = 0
    names = {n.name for n in graph.nodes}

    for real_node in list(graph.nodes):
        if _target(real_node) not in ("aten.real.default", "aten.real"):
            continue
        fft_node = real_node.args[0] if real_node.args else None
        if not isinstance(fft_node, fx.Node):
            continue
        if _target(fft_node) not in ("aten.fft_fftn.default", "aten.fft_fftn"):
            continue
        # fft_fftn 只能被这个 real 消费，避免漏改其它读者
        if any(u is not real_node for u in fft_node.users):
            continue
        x = fft_node.args[0] if fft_node.args else None
        if not isinstance(x, fx.Node):
            continue
        xval = x.meta.get("val")
        if not isinstance(xval, torch.Tensor):
            continue
        if xval.dtype != torch.float32 or xval.ndim != 3:
            continue
        # 要求 torch.fft.fftn(x, s=None, dim=(-2,-1), norm='backward'/'None')
        s_arg = fft_node.args[1] if len(fft_node.args) > 1 else fft_node.kwargs.get("s")
        dim_arg = fft_node.args[2] if len(fft_node.args) > 2 else fft_node.kwargs.get("dim")
        norm = fft_node.kwargs.get("norm")
        if len(fft_node.args) > 3:
            norm = fft_node.args[3]
        if s_arg is not None:
            continue
        if not isinstance(dim_arg, (list, tuple)) or len(dim_arg) != 2:
            continue
        dims = tuple(int(d) % 3 for d in dim_arg)
        if dims != (1, 2):
            continue
        if norm not in (None, "backward"):
            continue
        batch, seq_len, hidden = (int(v) for v in xval.shape)
        if batch <= 0 or seq_len <= 0 or hidden <= 0:
            continue
        if seq_len * seq_len > (1 << 21) or hidden * hidden > (1 << 21):
            continue

        lock: set[str] = set()

        def uniq(base: str) -> str:
            cand = base
            i = 1
            while cand in names or cand in lock:
                i += 1
                cand = f"{base}_{i}"
            lock.add(cand)
            return cand

        def mk(target, args, kwargs, base, shape, dtype=torch.float32):
            nm = uniq(base)
            nn = graph.create_node(
                "call_function", target, tuple(args), dict(kwargs), name=nm
            )
            nn.meta["val"] = torch.empty(tuple(shape), dtype=dtype, device="meta")
            return nn

        def trig_matrix(kind: str, n: int, tag: str) -> fx.Node:
            idx = mk(
                torch.ops.aten.arange.start_step,
                (0, n, 1),
                {"dtype": torch.float32},
                f"{kind}_{tag}_fnet_idx",
                (n,),
            )
            col = mk(
                torch.ops.aten.unsqueeze.default,
                (idx, 1),
                {},
                f"{kind}_{tag}_fnet_col",
                (n, 1),
            )
            row = mk(
                torch.ops.aten.unsqueeze.default,
                (idx, 0),
                {},
                f"{kind}_{tag}_fnet_row",
                (1, n),
            )
            scale = mk(
                torch.ops.aten.full.default,
                ([1], 2.0 * math.pi / float(n)),
                {"dtype": torch.float32},
                f"{kind}_{tag}_fnet_scale",
                (1,),
            )
            prod = mk(
                torch.ops.aten.mul.Tensor,
                (col, row),
                {},
                f"{kind}_{tag}_fnet_prod",
                (n, n),
            )
            angle = mk(
                torch.ops.aten.mul.Tensor,
                (prod, scale),
                {},
                f"{kind}_{tag}_fnet_angle",
                (n, n),
            )
            if kind == "cos":
                target = torch.ops.aten.cos.default
            else:
                target = torch.ops.aten.sin.default
            return mk(target, (angle,), {}, f"{kind}_{tag}_fnet", (n, n))

        with graph.inserting_before(real_node):
            c_seq = trig_matrix("cos", seq_len, "seq")
            s_seq = trig_matrix("sin", seq_len, "seq")
            c_hid = trig_matrix("cos", hidden, "hid")
            s_hid = trig_matrix("sin", hidden, "hid")

            def einsum(eq, a, b, base, shape):
                return mk(
                    torch.ops.aten.einsum.default,
                    (eq, [a, b]),
                    {},
                    base,
                    shape,
                )

            out_shape = (batch, seq_len, hidden)
            ec_h = einsum("bjk,kv->bjv", x, c_hid, "fnet_ec_h", out_shape)
            ec = einsum("ju,bjv->buv", c_seq, ec_h, "fnet_ec", out_shape)
            es_h = einsum("bjk,kv->bjv", x, s_hid, "fnet_es_h", out_shape)
            es = einsum("ju,bjv->buv", s_seq, es_h, "fnet_es", out_shape)
            result = mk(
                torch.ops.aten.sub.Tensor,
                (ec, es),
                {},
                "fnet_real",
                out_shape,
            )

        real_node.replace_all_uses_with(result)
        graph.erase_node(real_node)
        if not fft_node.users:
            graph.erase_node(fft_node)
        rewritten += 1

    return rewritten