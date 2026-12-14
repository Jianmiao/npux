"""把 rotate_half 的 Concat([-x2, x1]) 改写成 MatMul(x, P)。

vpux 的 UnrollPermuteDMA 对 4D 张量最后一维做 Concat 时会报
"merged sub output shape [8,4] is not equal to 3"，Qwen3.5 的
rotate_half 正好踩中。MatMul 是 NPU 的强算子，等价且更稳。
"""
import numpy as np
import onnx
from onnx import helper, numpy_helper


def _const_arr(model, name):
    for init in model.graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    for node in model.graph.node:
        if node.op_type == "Constant" and node.output[0] == name:
            return numpy_helper.to_array(node.attribute[0].t)
    return None


def _vi_shape(model, name):
    for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        if vi.name == name and vi.type.tensor_type.HasField("shape"):
            return [d.dim_value for d in vi.type.tensor_type.shape.dim]
    return None


def rewrite_rotate_half(model):
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    changed = 0
    for cat in list(g.node):
        if cat.op_type != "Concat" or len(cat.input) != 2:
            continue
        axis = None
        for a in cat.attribute:
            if a.name == "axis":
                axis = a.i
        if axis is None or axis < 0:
            rank = len(_vi_shape(model, cat.output[0]) or [])
            axis = axis + rank if axis is not None else rank - 1

        branches = []
        data_name = None
        ok = True
        for inp in cat.input:
            neg = False
            src = prod.get(inp)
            if src is not None and src.op_type in ("Neg", "Mul"):
                if src.op_type == "Neg":
                    neg = True
                    sl = prod.get(src.input[0])
                else:
                    # Mul by -1.0
                    c = _const_arr(model, src.input[1]) if len(src.input) > 1 else None
                    if c is None or not np.allclose(c, -1.0):
                        ok = False
                        break
                    neg = True
                    sl = prod.get(src.input[0])
            else:
                sl = src
            if sl is None or sl.op_type != "Slice":
                ok = False
                break
            x = sl.input[0]
            if data_name is None:
                data_name = x
            elif data_name != x:
                ok = False
                break
            starts = _const_arr(model, sl.input[1])
            ends = _const_arr(model, sl.input[2])
            axes = _const_arr(model, sl.input[3]) if len(sl.input) > 3 else None
            steps = _const_arr(model, sl.input[4]) if len(sl.input) > 4 else None
            if starts is None or ends is None:
                ok = False
                break
            if axes is not None and len(np.ravel(axes)) != 1:
                ok = False
                break
            if steps is not None and len(np.ravel(steps)) != 1:
                ok = False
                break
            if axes is not None and int(np.ravel(axes)[0]) != axis:
                ok = False
                break
            if steps is not None and int(np.ravel(steps)[0]) != 1:
                ok = False
                break
            s = int(np.ravel(starts)[0])
            e = int(np.ravel(ends)[0])
            xshape = _vi_shape(model, x)
            outshape = _vi_shape(model, sl.output[0])
            if xshape is None or outshape is None:
                ok = False
                break
            dim = int(xshape[axis])
            n = int(outshape[axis])
            if s < 0:
                s += dim
            # e 可能是 INT64_MAX，按 dim 截断
            e = min(e, dim) if e >= 0 else e + dim
            if e - s != n:
                ok = False
                break
            branches.append((s, n, neg, sl))
        if not ok or not branches:
            continue
        # Concat 输出长度 = 各分支长度之和，矩阵只在对应列填符号。
        xshape = _vi_shape(model, data_name)
        dim = int(xshape[axis])
        P = np.zeros((dim, dim), np.float32)
        pos = 0
        for s, n, neg, _ in branches:
            for j in range(n):
                P[s + j, pos + j] = -1.0 if neg else 1.0
            pos += n
        if pos != dim:
            continue

        inits = [i.name for i in g.initializer]
        pname = cat.name + "/rotate_P"
        if pname not in inits:
            g.initializer.append(numpy_helper.from_array(P, pname))
        matmul = helper.make_node("MatMul", [data_name, pname], [cat.output[0]],
                                  name=cat.name + "/rotmat")
        g.node.append(matmul)

        # 删掉原 Concat 与只服务于它的 Neg/Slice
        to_del = [cat]
        seen = {id(cat)}
        for _, _, _, sl in branches:
            for nnode in (consumers.get(sl.output[0], [])):
                if nnode.op_type in ("Neg", "Mul") and id(nnode) not in seen:
                    to_del.append(nnode)
                    seen.add(id(nnode))
            if len(consumers.get(sl.output[0], [])) <= 2 and id(sl) not in seen:
                to_del.append(sl)
                seen.add(id(sl))
        for nnode in to_del:
            if nnode in list(g.node):
                g.node.remove(nnode)
        changed += 1

    if changed:
        # 从图输出反向 BFS 求活跃节点
        prod2 = {o: n for n in g.node for o in n.output}
        live_names = set(o.name for o in g.output)
        live_nodes = set()
        stack = list(live_names)
        while stack:
            nm = stack.pop()
            n = prod2.get(nm)
            if n is None or id(n) in live_nodes:
                continue
            live_nodes.add(id(n))
            for i in n.input:
                if i not in live_names:
                    live_names.add(i)
                    stack.append(i)
        keep = [n for n in g.node if id(n) in live_nodes]
        del g.node[:]
        g.node.extend(keep)
        # 按依赖关系重排，前端按 graph.node 顺序建图
        pm = {o: n for n in g.node for o in n.output}
        done, order = set(), []
        def visit(n):
            if id(n) in done:
                return
            done.add(id(n))
            for i in n.input:
                p = pm.get(i)
                if p is not None:
                    visit(p)
            order.append(n)
        for n in list(g.node):
            visit(n)
        del g.node[:]
        g.node.extend(order)
    return changed
