"""S7-18c：静态形状传播。

ONNX 自带的 `infer_shapes` 对这份 bert 覆盖不全（PyTorch 导出时大量中间张量没有
value_info），下游 DevExec 按 shape 分配显存，缺一个就 KeyError。这里按算子语义补一遍，
纯静态、只看 shape/权重常量，不碰数据。
"""
import numpy as np

_UNARY_SAME = ("Relu", "Clip", "Erf", "Sqrt", "Softmax", "Identity", "Cast",
               "LayerNormalization", "Exp", "Abs", "Neg", "Tanh", "Sigmoid",
               "LeakyRelu", "Gelu", "Reciprocal", "Softplus", "Silu", "Cos",
               "Sin", "Log", "Floor", "Ceil", "Round", "Sign",
               # 归一化层是逐元素重标定，形状跟着输入走。漏了它们，
               # value_info 里的 (-1,C,-1) 会被当成有效形状，一路把后面的
               # Reshape/卷积全推成 -1，最后 Reshape 的目标形状算不出来、
               # 直接被 vpux 判成零尺寸（2026-12-15 真实 UNet level 踩到）。
               "InstanceNormalization", "GroupNormalization", "BatchNormalization",
               "MVN", "LpNormalization")


def propagate(ops, shapes, weights, dtypes=None):
    """就地补 shapes（和 dtypes），返回补了多少个。"""

    def S(n):
        v = shapes.get(n)
        if n in shapes and v is not None:
            return v
        # 权重/常量张量没有 shape 记录（它们不进 shapes 表），但它们的形状是已知的，
        # 拿索引/axes/shape 常量当输入的那些算子（Gather/Unsqueeze/Reshape/Slice）全靠它。
        if n is not None and n in weights:
            return tuple(int(d) for d in np.asarray(weights[n]).shape)
        return None

    def vec(n):
        if n is None or n not in weights:
            return None
        return [int(v) for v in np.ravel(weights[n])]

    added = 0
    for op in ops:
        outs = [o for o in op.outputs if o]
        if not outs:
            continue
        name = outs[0]
        # ONNX value_info 就是导出时的真实语义，优先信它；只有它没给（或给了空元组这种
        # 明确无效的值）时才由这里兜底。折叠求值出来的常量不一定比它准——qkv 拆头那段
        # Reshape 的目标，折叠给 [128,768]，ONNX 给 (128,1,12,64)，实测后者才对。
        # Size 输出是 0 维标量；ConstantOfShape 的 shape 来自它的输入常量。
        # 不补这两条，图输出 shape 会留成 0，后面按 shape 分配缓冲直接崩。
        if op.type == "Size":
            for o in outs:
                shapes[o] = ()
            added += 1
            continue
        if op.type == "ConstantOfShape":
            _ins = op.inputs
            dims = vec(_ins[0]) if _ins and _ins[0] else None
            if dims:
                for o in outs:
                    shapes[o] = tuple(int(d) for d in dims)
                added += 1
                continue

        existing = S(name)
        # torch legacy exporter 的 opset11 Resize 只有两个输入 (X, sizes)，
        # 但 ONNX 自带的 shape inference 会把 sizes 当 scales 推成 [1,256,1,1]。
        # DeepLab 的 ASPP 分支因此把 28x28 的 Concat 推炸，这里优先按 sizes 覆盖。
        if op.type == "Resize" and len(op.inputs) == 2 and op.inputs[1] in weights:
            s0 = S(op.inputs[0])
            tgt = vec(op.inputs[1])
            if s0 and tgt and len(tgt) == len(s0):
                shapes[name] = tuple(int(v) for v in tgt)
                added += 1
                continue
        # value_info 里有 0/-1 这类未知维时不能当成有效 shape 直接跳过，
        # 否则 Resize/Pad 的兜底永远轮不到，VCL 形状推导会拿到 [0,0,0,0]。
        if existing and all(int(d) > 0 for d in existing):
            continue
        t, a, ins = op.type, op.attrs, op.inputs

        def si(i):
            return S(ins[i]) if i < len(ins) else None

        out = None
        try:
            if t == "Transpose":
                s0 = si(0)
                perm = a.get("perm")
                perm = (list(range(len(s0)))[::-1] if not perm
                        else [int(v) for v in perm])
                out = tuple(s0[p] for p in perm)
            elif t in _UNARY_SAME:
                out = si(0)
            elif t in ("Equal", "Greater", "Less"):
                sa, sb = si(0), si(1)
                if sa is not None and sb is not None:
                    r = max(len(sa), len(sb))
                    o = []
                    for d in range(r):
                        da = sa[len(sa) - 1 - d] if d < len(sa) else 1
                        db = sb[len(sb) - 1 - d] if d < len(sb) else 1
                        o.append(da if db == 1 else db)
                    out = tuple(reversed(o))
            elif t == "Not":
                out = si(0)
            elif t == "Where":
                ss = [si(i) for i in range(3) if i < len(ins) and si(i) is not None]
                if ss:
                    r = max(len(x) for x in ss)
                    o = []
                    for d in range(r):
                        dims = [x[len(x) - 1 - d] if d < len(x) else 1 for x in ss]
                        o.append(max(dims))
                    out = tuple(reversed(o))
            elif t in ("GlobalAveragePool", "GlobalMaxPool"):
                s0 = si(0)
                if s0 and len(s0) >= 2:
                    out = tuple(s0[:2]) + (1,) * (len(s0) - 2)
            elif t == "Flatten":
                s0 = si(0)
                if s0:
                    ax = int(a.get("axis", 1))
                    if ax < 0:
                        ax += len(s0)
                    out = (int(np.prod(s0[:ax])) if ax > 0 else 1,
                           int(np.prod(s0[ax:])) if ax < len(s0) else 1)
            elif t in ("Add", "Mul", "Div", "Sub", "Pow", "Max", "Min"):
                sa, sb = si(0), si(1)
                if sa is not None and sb is not None:
                    r = max(len(sa), len(sb))
                    o = []
                    for d in range(r):
                        da = sa[len(sa) - 1 - d] if d < len(sa) else 1
                        db = sb[len(sb) - 1 - d] if d < len(sb) else 1
                        o.append(da if db == 1 else db)
                    out = tuple(reversed(o))
            elif t == "Gather":
                s0, s1 = si(0), si(1)
                if s0 is not None and s1 is not None:
                    ax = int(a.get("axis", 0)) % len(s0)
                    out = s0[:ax] + tuple(s1) + s0[ax + 1:]
            elif t == "Conv":
                s0 = si(0)
                w = weights.get(ins[1]) if len(ins) > 1 else None
                if s0 is not None and w is not None and len(s0) >= 3:
                    n = len(s0) - 2
                    k = list(a.get("kernel_shape", w.shape[2:]))
                    pads = list(a.get("pads", [0] * (2 * n)))
                    strides = list(a.get("strides", [1] * n))
                    dils = list(a.get("dilations", [1] * n))
                    o = [int(s0[0]), int(w.shape[0])]
                    for i in range(n):
                        eff = (int(k[i]) - 1) * int(dils[i]) + 1
                        o.append((int(s0[2 + i]) + int(pads[i]) + int(pads[i + n]) - eff)
                                 // int(strides[i]) + 1)
                    out = tuple(o)
            elif t == "Reshape":
                tgt = vec(ins[1]) if len(ins) > 1 else None
                s0 = si(0)
                if tgt is not None and s0:
                    total = int(np.prod(s0))
                    o = []
                    for i, v in enumerate(tgt):
                        if v == 0:
                            o.append(s0[i] if i < len(s0) else 1)
                        elif v == -1:
                            known = 1
                            for x in o:
                                known *= x
                            o.append(total // known if known else -1)
                        else:
                            o.append(v)
                    out = tuple(o)
            elif t == "Pad":
                # Swin 的窗口 Pad 没有被 ONNX value_info 覆盖，pads 又是运行时常量。
                # 这里先按「pad 不改变秩、未知 pad 量时保持输入维度」兜底，避免
                # shape_of 返回 0 后把下游 Shape→Div→Reshape 链折成非法形状。
                s0 = si(0)
                pads = vec(ins[1]) if len(ins) > 1 else None
                if s0:
                    r = len(s0)
                    if pads and len(pads) == 2 * r:
                        out = tuple(int(s0[i]) + pads[i] + pads[r + i] for i in range(r))
                    else:
                        out = tuple(s0)
            elif t == "Resize":
                # torchvision DeepLab 的 ASPP 里 Interpolate 输出没被 value_info 覆盖，
                # 下游 Concat 拿 [0,0,0,0] 会在 VCL 形状推导里直接炸。
                s0 = si(0)
                if s0:
                    # torch legacy exporter 对 opset11 的 Resize 只发两个输入
                    # (X, sizes)，不为 roi/scales 留空；这里按长度判断是 sizes。
                    if len(ins) == 2 and ins[1] in weights:
                        tgt = vec(ins[1])
                        if tgt and len(tgt) == len(s0):
                            out = tuple(int(v) for v in tgt)
                            added += 1
                            shapes[name] = out
                            continue
                    sizes = vec(ins[3]) if len(ins) > 3 and ins[3] else None
                    scales = vec(ins[2]) if len(ins) > 2 and ins[2] else None
                    if sizes:
                        out = tuple(int(v) for v in sizes)
                    elif scales and len(scales) == len(s0):
                        out = tuple(max(1, int(np.floor(s0[i] * scales[i]))) for i in range(len(s0)))
                    else:
                        out = tuple(s0)
            elif t in ("Squeeze", "Unsqueeze"):
                s0 = si(0)
                ax = a.get("axes")
                if ax is None and len(ins) > 1:
                    ax = vec(ins[1])
                if ax is not None and not isinstance(ax, (list, tuple)):
                    ax = [ax]
                if t == "Unsqueeze":
                    n = len(s0) + len(ax or [0])
                    ax = [int(x) % n for x in (ax or [0])]
                    o = list(s0)
                    for x in sorted(ax):
                        o.insert(x, 1)
                    out = tuple(o)
                else:
                    if ax is None:
                        out = tuple(d for d in s0 if d != 1)
                    else:
                        drop = {int(x) % len(s0) for x in ax}
                        out = tuple(d for i, d in enumerate(s0) if i not in drop)
            elif t == "Concat":
                ss = [S(n) for n in ins if S(n)]
                if ss:
                    ax = int(a.get("axis", 0)) % len(ss[0])
                    o = list(ss[0])
                    o[ax] = sum(s[ax] for s in ss)
                    out = tuple(o)
            elif t in ("MatMul", "Gemm"):
                s0, s1 = si(0), si(1)
                if s0 and s1:
                    if t == "Gemm":
                        m = s0[-2]
                        n = s1[-2] if int(a.get("transB", 0)) else s1[-1]
                        out = tuple(s0[:-2]) + (m, n)
                    else:
                        out = tuple(s0[:-1]) + (s1[-1],)
            elif t == "Slice":
                s0 = si(0)
                st = vec(ins[1]) if len(ins) > 1 else None
                en = vec(ins[2]) if len(ins) > 2 else None
                ax = vec(ins[3]) if len(ins) > 3 else None
                sp = vec(ins[4]) if len(ins) > 4 else None
                if s0 and st is not None and en is not None:
                    o = list(s0)
                    ax = ax or list(range(len(st)))
                    for i, axis_i in enumerate(ax):
                        axis_i %= len(s0)
                        dim = s0[axis_i]
                        step = sp[i] if sp else 1
                        st_i, en_i = int(st[i]), int(en[i])
                        if step == 0:
                            continue
                        # ONNX/Python Slice 的负步长 + 极负 end（Swin 用
                        # -9223372036854775807 表示“反向走到头”）必须先归一化再
                        # 夹到 [0, dim] / [-1, dim-1]，否则会算出 2^63 的假维度。
                        if st_i < 0:
                            st_i += dim
                        if en_i < 0:
                            en_i += dim
                        if step > 0:
                            b = max(0, min(dim, st_i))
                            e = max(0, min(dim, en_i))
                            n = max(0, (e - b + step - 1) // step)
                        else:
                            b = max(0, min(dim - 1, st_i))
                            e = max(-1, min(dim - 1, en_i))
                            n = max(0, (b - e + (-step) - 1) // (-step))
                        o[axis_i] = n
                    out = tuple(o)
        except Exception:
            out = None

        if out is not None:
            tgt = tuple(int(v) for v in out)
            if shapes.get(name) != tgt:
                shapes[name] = tgt
                added += 1
            if dtypes is not None and name not in dtypes:
                dtypes[name] = "float32"
    return added
