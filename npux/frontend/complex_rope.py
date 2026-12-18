"""X28：把 torch.export 图里的复数 RoPE 子图改写为实数 sin/cos 运算。

背景
----
DeepSeek-V2（以及部分使用 ``view_as_complex`` 写 RoPE 的模型）在导出图里留下
``aten.polar / aten.view_as_complex / 复数 aten.mul / aten.view_as_real``。
NPUX 的 IR / vpux 后端没有复数张量类型，这些节点会作为不支持算子整体回退 CPU，
并把 MLA attention 切成多段。

做法
----
在 ``torch.export`` 完成、``wrap_with_set_grad_enabled`` HOP 内联之后，遍历 FX
图，把每个 complex64 值映射为一对 ``(real, imag)`` 浮点节点：

- ``polar(|z|, θ) -> (|z|·cos θ, |z|·sin θ)``（cos/sin 节点的名字以 cos_/sin_
  开头，后续 X25 的 trig_fold 会把静态 RoPE 表折成常量权重）；
- ``view_as_complex(x[..., 0:2]) -> (x[..., 0], x[..., 1])``；
- 复数乘 ``(ar+i·ai)(br+i·bi) = (ar·br-ai·bi) + i(ar·bi+ai·br)``；
- 复数加减、×实数标量/张量、复数 cast、以及 unsqueeze/reshape/view/expand/
  slice/transpose/select/flatten/contiguous 这类形状操作逐分量套用；
- ``view_as_real((r, i)) -> stack([r, i], dim=-1)``。

无法识别的复数节点保留原样（图上仍有复数节点时仅这些节点按原逻辑回退，不破坏
其余实数子图）。改写成功返回替换的复数算子数；失败/无复数返回 0。
"""

from __future__ import annotations

import torch
import torch.fx as fx


def _is_complex_val(v) -> bool:
    return isinstance(v, torch.Tensor) and bool(v.is_complex())


def _dtype_for_complex(v: torch.Tensor) -> torch.dtype:
    if v.dtype == torch.complex128:
        return torch.float64
    return torch.float32


_SHAPE_OPS = None


def _shape_ops():
    global _SHAPE_OPS
    if _SHAPE_OPS is None:
        _SHAPE_OPS = {
            torch.ops.aten.unsqueeze.default,
            torch.ops.aten.squeeze.dim,
            torch.ops.aten.squeeze.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten.view.default,
            torch.ops.aten.expand.default,
            torch.ops.aten.transpose.int,
            torch.ops.aten.permute.default,
            torch.ops.aten.slice.Tensor,
            torch.ops.aten.select.int,
            torch.ops.aten.flatten.using_ints,
            torch.ops.aten.contiguous.default,
        }
    return _SHAPE_OPS


def apply_complex_rope_rewrite(ep) -> int:
    """原地改写导出图中的复数 RoPE；返回改写的复数算子数。"""
    try:
        graph = ep.graph
        graph_module = getattr(ep, "graph_module", None)
    except Exception:
        return 0
    if graph is None:
        return 0
    nodes = list(graph.nodes)
    if not any(_is_complex_val(n.meta.get("val")) for n in nodes):
        return 0

    names = {n.name for n in graph.nodes}
    names_lock = set()

    def uniq(base: str) -> str:
        cand = base
        i = 1
        while cand in names or cand in names_lock:
            i += 1
            cand = f"{base}_{i}"
        names_lock.add(cand)
        return cand

    def node_val(n):
        return n.meta.get("val")

    def is_cnode(n) -> bool:
        return isinstance(n, fx.Node) and _is_complex_val(node_val(n))

    class _Rewriter:
        def __init__(self):
            self.cur: fx.Node | None = None
            self.cmap: dict[fx.Node, tuple[fx.Node, fx.Node]] = {}
            self.erase: list[fx.Node] = []
            self.count = 0
            self.failed = False

        def mk(self, template, target, args, kwargs, shape, dtype=torch.float32,
               name_base: str = "") -> fx.Node:
            if self.cur is None:
                raise RuntimeError("no insertion point")
            nm = uniq(name_base or f"{template.name}_tmp")
            with graph.inserting_before(self.cur):
                nn = graph.create_node("call_function", target, tuple(args),
                                       dict(kwargs), name=nm)
            nn.meta = dict(template.meta)
            nn.meta["val"] = torch.empty(
                tuple(int(x) for x in shape), dtype=dtype, device="meta"
            )
            return nn

        def mul(self, template, a, b, shape):
            return self.mk(template, torch.ops.aten.mul.Tensor, (a, b), {},
                           shape, torch.float32, f"{template.name}_mul")

        def add(self, template, a, b, shape):
            return self.mk(template, torch.ops.aten.add.Tensor, (a, b), {},
                           shape, torch.float32, f"{template.name}_add")

        def sub(self, template, a, b, shape):
            return self.mk(template, torch.ops.aten.sub.Tensor, (a, b), {},
                           shape, torch.float32, f"{template.name}_sub")

        def zero_like(self, template, shape, dtype):
            # 用 reduce? 简单常量 0 + expand 由后续 broadcast 处理：直接发 full
            return self.mk(template, torch.ops.aten.zeros.default,
                           (list(shape),), {"dtype": dtype}, shape, dtype,
                           f"{template.name}_zeros")

        def pair_operand(self, x):
            if isinstance(x, fx.Node):
                if x in self.cmap:
                    return ("complex", self.cmap[x])
                if is_cnode(x):
                    return None  # 上游复数未改写
            return ("real", x)

        def handle_polar(self, node):
            v = node_val(node)
            shape = tuple(int(x) for x in v.shape)
            dtype = _dtype_for_complex(v)
            mag = node.args[0] if len(node.args) > 0 else node.kwargs.get("abs")
            angle = node.args[1] if len(node.args) > 1 else node.kwargs.get("angle")
            if not isinstance(angle, fx.Node):
                return False
            ashr = tuple(int(x) for x in node_val(angle).shape)
            c = self.mk(node, torch.ops.aten.cos.default, (angle,), {}, ashr,
                        dtype, uniq_prefix("cos_", node.name))
            s = self.mk(node, torch.ops.aten.sin.default, (angle,), {}, ashr,
                        dtype, uniq_prefix("sin_", node.name))
            re = self.mul(node, c, mag, shape)
            im = self.mul(node, s, mag, shape)
            self.cmap[node] = (re, im)
            self.erase.append(node)
            self.count += 1
            return True

        def handle_view_as_complex(self, node):
            v = node_val(node)
            out_shape = tuple(int(x) for x in v.shape)
            dtype = _dtype_for_complex(v)
            x = node.args[0]
            if not isinstance(x, fx.Node):
                return False
            re = self.mk(node, torch.ops.aten.select.int, (x, -1, 0), {},
                         out_shape, dtype, f"{node.name}_re")
            im = self.mk(node, torch.ops.aten.select.int, (x, -1, 1), {},
                         out_shape, dtype, f"{node.name}_im")
            self.cmap[node] = (re, im)
            self.erase.append(node)
            self.count += 1
            return True

        def handle_view_as_real(self, node):
            v = node_val(node)
            out_shape = tuple(int(x) for x in v.shape)
            pair = self.pair_operand(node.args[0])
            if not pair or pair[0] != "complex":
                return False
            r, i = pair[1]
            st = self.mk(node, torch.ops.aten.stack.default, ([r, i], -1), {},
                         out_shape, torch.float32, f"{node.name}_stack")
            node.replace_all_uses_with(st)
            self.erase.append(node)
            self.count += 1
            return True

        def handle_cast(self, node):
            # complex -> complex cast（to.dtype_layout / to.dtype）：恒等
            x = node.args[0] if node.args else node.kwargs.get("self")
            if not isinstance(x, fx.Node) or x not in self.cmap:
                return False
            # 只在输出仍是复数时按恒等处理
            if not _is_complex_val(node_val(node)):
                return False
            self.cmap[node] = self.cmap[x]
            self.erase.append(node)
            self.count += 1
            return True

        def handle_shape(self, node):
            x = node.args[0] if node.args else None
            if not isinstance(x, fx.Node) or x not in self.cmap:
                return False
            r, i = self.cmap[x]
            v = node_val(node)
            out_shape = tuple(int(x) for x in v.shape)
            dtype = _dtype_for_complex(v)
            tgt = node.target
            rest_args = tuple(node.args[1:])
            re = self.mk(node, tgt, (r,) + rest_args, node.kwargs, out_shape,
                         dtype, f"{node.name}_re")
            im = self.mk(node, tgt, (i,) + rest_args, node.kwargs, out_shape,
                         dtype, f"{node.name}_im")
            self.cmap[node] = (re, im)
            self.erase.append(node)
            self.count += 1
            return True

        def handle_binary(self, node):
            a = node.args[0]
            b = node.args[1]
            pa = self.pair_operand(a)
            pb = self.pair_operand(b)
            if pa is None or pb is None:
                return False
            v = node_val(node)
            out_shape = tuple(int(x) for x in v.shape)
            tgt = node.target
            is_mul = tgt == torch.ops.aten.mul.Tensor
            is_add = tgt == torch.ops.aten.add.Tensor
            is_sub = tgt == torch.ops.aten.sub.Tensor
            if not (is_mul or is_add or is_sub):
                return False
            if not (_is_complex_val(v) or pa[0] == "complex" or pb[0] == "complex"):
                return False
            if pa[0] == "complex" and pb[0] == "complex":
                ar, ai = pa[1]
                br, bi = pb[1]
                if is_mul:
                    t1 = self.mul(node, ar, br, out_shape)
                    t2 = self.mul(node, ai, bi, out_shape)
                    re = self.sub(node, t1, t2, out_shape)
                    t3 = self.mul(node, ar, bi, out_shape)
                    t4 = self.mul(node, ai, br, out_shape)
                    im = self.add(node, t3, t4, out_shape)
                elif is_add:
                    re = self.add(node, ar, br, out_shape)
                    im = self.add(node, ai, bi, out_shape)
                else:
                    re = self.sub(node, ar, br, out_shape)
                    im = self.sub(node, ai, bi, out_shape)
            elif pa[0] == "complex":
                ar, ai = pa[1]
                if is_mul:
                    re = self.mul(node, ar, b, out_shape)
                    im = self.mul(node, ai, b, out_shape)
                elif is_add:
                    re = self.add(node, ar, b, out_shape)
                    im = ai
                else:
                    re = self.sub(node, ar, b, out_shape)
                    im = ai
            else:
                br, bi = pb[1]
                if is_mul:
                    re = self.mul(node, br, a, out_shape)
                    im = self.mul(node, bi, a, out_shape)
                elif is_add:
                    re = self.add(node, br, a, out_shape)
                    im = bi
                else:
                    # real - complex
                    re = self.sub(node, a, br, out_shape)
                    ne = self.mul(node, bi, -1.0, out_shape)
                    im = ne
            self.cmap[node] = (re, im)
            self.erase.append(node)
            self.count += 1
            return True

        def process(self, node: fx.Node) -> None:
            self.cur = node
            tgt = node.target
            if node.op == "call_function":
                tname = str(tgt)
                if "_assert_tensor_metadata" in tname:
                    self.erase.append(node)
                    return
                if tgt == torch.ops.aten.polar.default:
                    if self.handle_polar(node):
                        return
                elif tgt == torch.ops.aten.view_as_complex.default:
                    if self.handle_view_as_complex(node):
                        return
                elif tgt == torch.ops.aten.view_as_real.default:
                    if self.handle_view_as_real(node):
                        return
                elif tgt in (torch.ops.aten.to.dtype_layout,
                             torch.ops.aten.to.dtype):
                    if self.handle_cast(node):
                        return
                elif tgt in _shape_ops():
                    if self.handle_shape(node):
                        return
                elif tgt in (torch.ops.aten.mul.Tensor,
                             torch.ops.aten.add.Tensor,
                             torch.ops.aten.sub.Tensor):
                    if self.handle_binary(node):
                        return

    def uniq_prefix(prefix: str, name: str) -> str:
        # 必须保留 cos/sin 前缀，供 trig_fold 判断函数类型
        return f"{prefix}{name}"

    rw = _Rewriter()
    for node in nodes:
        if node.op == "output" or node.op == "placeholder":
            continue
        try:
            rw.process(node)
        except Exception:
            # 任意单点失败不影响其他节点；保留未改写节点给原回退逻辑
            continue

    changed = 0
    # 先删 assert/已替换的 view_as_real 等；再按逆拓扑删原复数节点（此时用户应已清空）
    for n in reversed(rw.erase):
        if n.op == "output":
            continue
        try:
            if not n.users:
                graph.erase_node(n)
                changed += 1
        except Exception:
            continue
    if changed:
        try:
            graph.lint()
        except Exception:
            pass
        if graph_module is not None and hasattr(graph_module, "recompile"):
            try:
                graph_module.recompile()
            except Exception:
                pass
    return changed