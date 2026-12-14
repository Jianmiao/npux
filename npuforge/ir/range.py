"""范围平衡（range balancing）：在只有 FP16 一条浮点通道的硬件上拿到 BF16 的动态范围。

背景
----
Meteor Lake NPU 的浮点通道只有 FP16：vpux 编译器直接拒绝 bf16 张量，
而声明为 f32 的图实际也按 f16 执行（见 bench/probe_bf16_npu.py 的结论）。
f16 的尾数（10 位）其实比 bf16（7 位）宽，缺的只是指数：上限 65504。

色块的成因是溢出而不是精度：中间激活一旦超过 65504 就变 inf，
归一化时 inf/inf 或 inf-inf 出 NaN，解码出来就是死色块。

做法
----
把每个张量看成「真实值 × 2^k」的存储形式，只对**线性链**做重参数化：

    MatMul / Gemm / Conv    W' = W · s_out/s_in ，b' = b · s_out
    Mul / Div 常量          c' = c · s_out/s_in
    Reshape / Transpose / Concat / Add(双张量) / MaxPool / Relu
                            尺度透明，要求两侧同尺度（同组）
    SiLU / Sigmoid / GeLU / Softmax / GroupNorm / LayerNorm
                            不满足 f(sx)=s·f(x)，两侧尺度锁死为 1

非线性算子入口的值必须真的落进 f16。这不是实现偷懒，是数学上不可绕：
SiLU(x/2^k) ≠ SiLU(x)/2^k。碰到这种点，本模块不修，只在报告里点名，
由调用方决定那一段走别的后端还是改结构。

幂次缩放的额外好处：2^k 在 f16 里是精确的，折进权重不引入任何舍入误差。
"""

from dataclasses import dataclass, field

import numpy as np

from npuforge.ir import Graph, Op, Tensor

# f16 上限
F16_MAX = 65504.0
# 缩放目标：留一倍余量，校准样本之外还有漂移空间
DEFAULT_LIMIT = 32768.0

# 能吸收尺度差的算子：权重是常量，直接折进去
FOLDABLE = {"MatMul", "Gemm", "Conv", "ConvTranspose"}

# 尺度透明：输出尺度必须等于输入尺度
# （Relu / LeakyRelu / PRelu / Abs / Max / Min 都满足 f(sx)=s·f(x)，s>0）
TRANSPARENT = {"Reshape", "Flatten", "Transpose", "Squeeze", "Unsqueeze",
               "Pad", "Slice", "Split", "Expand", "Tile", "Gather", "Identity",
               "Concat", "Relu", "LeakyRelu", "PRelu", "Abs", "Max", "Min",
               "MaxPool", "Neg"}

# 双输入且要求两路同尺度（残差、逐元素加减）
SAME_SCALE = {"Add", "Sub", "AveragePool"}

# 不满足 f(sx)=s·f(x)：所有相关张量锁死尺度 1
NONLINEAR = {"Silu", "Sigmoid", "Tanh", "Gelu", "Erf", "Softmax", "LogSoftmax",
             "Exp", "Log", "Sqrt", "Pow", "Reciprocal", "HardSwish",
             "HardSigmoid", "Softplus", "Softsign", "Selu", "Clip", "Round",
             "Ceil", "LayerNormalization", "BatchNormalization",
             "GroupNormalization", "InstanceNormalization", "MVN", "LRN",
             "ReduceMean", "ReduceSum", "ReduceProd", "GlobalAveragePool"}

# 乘除常量：可以吸收任意尺度比
SCALE_CONST = {"Mul", "Div"}


# 归一化算子对输入的尺度不敏感：GN(s·x) == GN(x)，s>0。
# 所以它前面的张量尺度自由——卷积输出可以直接缩放，不用再缩放回来。
SCALE_INVARIANT_INPUT = {"GroupNormalization", "GroupNorm", "InstanceNormalization",
                         "BatchNormalization", "LayerNormalization"}


@dataclass
class Report:
    """一次范围平衡的结果。"""

    limit: float = DEFAULT_LIMIT
    scales: dict = field(default_factory=dict)      # tensor -> 2^k
    folded: int = 0                                  # 折进权重的次数
    inserted: int = 0                                # 插入 Mul 的次数
    breaches: list = field(default_factory=list)     # [(tensor, absmax, 说明)]
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"limit={self.limit:g}  折叠={self.folded}  插入Mul={self.inserted}"]
        if self.scales:
            k = [int(round(np.log2(v))) for v in self.scales.values()]
            lines.append(f"缩放张量 {len(self.scales)} 个，k ∈ [{min(k)}, {max(k)}]")
        if self.breaches:
            lines.append(f"硬阻塞 {len(self.breaches)} 处：")
            for name, amax, why in self.breaches:
                lines.append(f"  - {name}  absmax={amax:.4g}  {why}")
        else:
            lines.append("无非线性边界溢出")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# P0 校准
# --------------------------------------------------------------------------

def calibrate(graph: Graph, feeds: dict) -> dict:
    """用参考实现跑一遍真实样本，记录每个张量的 absmax。

    复用 numpy 执行器的算子实现，不另写一套语义；结果只在内存里。
    """
    from npuforge.backends.cpu.executor import OPS

    vals = {}
    for k, a in graph.weights.items():
        vals[k] = np.asarray(a) if hasattr(a, "shape") else a
    vals.update({k: np.asarray(v) for k, v in feeds.items()})

    ranges = {}

    def touch(name, arr):
        a = np.asarray(arr)
        if a.dtype == np.bool_ or not np.issubdtype(a.dtype, np.floating):
            return
        m = float(np.max(np.abs(a))) if a.size else 0.0
        if np.isfinite(m) and m > ranges.get(name, -1.0):
            ranges[name] = m

    for name, arr in vals.items():
        if name in graph.weights:
            continue
        touch(name, arr)

    for node in graph.topo():
        fn = OPS.get(node.type)
        if fn is None:
            raise NotImplementedError(f"校准遇到未实现算子 {node.type}（{node.name}）")
        out = fn(node, vals)
        for name, arr in out.items():
            touch(name, arr)
        vals.update(out)

    return ranges


# --------------------------------------------------------------------------
# P1 规划
# --------------------------------------------------------------------------

def _activation_operands(graph: Graph):
    """每个算子的哪些输入是激活（不是权重/常量）。"""
    out = {}
    for op in graph.ops:
        idx = [i for i, n in enumerate(op.inputs) if n not in graph.weights]
        out[op.name] = idx
    return out


def pinned_tensors(graph: Graph) -> dict:
    """尺度必须为 1 的张量 -> 原因。"""
    pin = {}
    for t in graph.inputs:
        pin[t.name] = "图输入"
    for t in graph.outputs:
        pin[t.name] = "图输出"
    for op in graph.ops:
        if op.type in NONLINEAR:
            # 归一化算子前面不钉：尺度会被消掉，缩放卷积输出是免费的
            if op.type not in SCALE_INVARIANT_INPUT:
                for n in op.inputs:
                    if n not in graph.weights:
                        pin.setdefault(n, f"{op.type} 入口")
            for n in op.outputs:
                pin.setdefault(n, f"{op.type} 出口")
    return pin


class _Groups:
    """并查集：被透明算子串起来的张量必须共用同一个尺度。"""

    def __init__(self):
        self.parent = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self):
        out = {}
        for n in list(self.parent):
            out.setdefault(self.find(n), []).append(n)
        return out


def _build_groups(graph: Graph) -> _Groups:
    g = _Groups()
    for op in graph.ops:
        acts = [n for n in op.inputs if n not in graph.weights]
        for n in op.inputs + op.outputs:
            if n not in graph.weights:
                g.find(n)
        if op.type in TRANSPARENT:
            for n in op.outputs:
                for a in acts:
                    g.union(a, n)
        elif op.type in SAME_SCALE and len(acts) >= 2:
            base = acts[0]
            for a in acts[1:]:
                g.union(base, a)
            for n in op.outputs:
                g.union(base, n)
        elif op.type in FOLDABLE:
            pass          # 权重吸收尺度差，上下游不必同组
        elif op.type in SCALE_CONST:
            pass          # 常量吸收尺度差
        elif op.type in NONLINEAR:
            pass          # 锁 1，各自独立
    return g


def plan(graph: Graph, ranges: dict, limit: float = DEFAULT_LIMIT) -> Report:
    """给每个张量分配 2^k 的存储尺度，并标出硬阻塞点。"""
    rep = Report(limit=limit)
    pin = pinned_tensors(graph)
    groups = _build_groups(graph)

    # 一个组里只要有一个张量被钉住，整组都钉住
    plan_k = {}
    for root, members in groups.groups().items():
        reasons = [pin[m] for m in members if m in pin]
        if reasons:
            for m in members:
                plan_k[m] = 0
            for m in members:
                amax = ranges.get(m, 0.0)
                if amax > F16_MAX * 0.9:
                    rep.breaches.append((m, amax, reasons[0] if m in pin else "同组受牵连"))
            continue
        amax = max((ranges.get(m, 0.0) for m in members), default=0.0)
        if amax <= 0.0:
            k = 0
        else:
            # 只往下压，不往上抬：目标是别溢出，把 4.5 抬到 32768 既没好处，
            # 还会把上一层权重放大到 f16 装不下（实测会把整条链炸成 NaN）
            k = min(0, int(np.floor(np.log2(limit / amax))))
            k = max(-40, k)
        for m in members:
            plan_k[m] = k

    # 只保留真正需要动的张量
    for name, k in plan_k.items():
        if k != 0:
            rep.scales[name] = float(2.0 ** k)
    rep.notes.append(f"分组 {len(groups.groups())} 个，钉住 {len(pin)} 个张量")
    return rep


# --------------------------------------------------------------------------
# P2 重写
# --------------------------------------------------------------------------

def _clone_weights(graph: Graph) -> dict:
    return {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
            for k, v in graph.weights.items()}


def rewrite(graph: Graph, rep: Report) -> Graph:
    """按 plan 重写图：能折进权重的折进去，折不了的地方插 Mul。"""
    scale = rep.scales
    weights = _clone_weights(graph)
    ops = []
    extra_ws = {}

    def s_of(name):
        return scale.get(name, 1.0)

    def const_mul(name, factor):
        """把权重/常量乘上 factor（原地改副本）。"""
        if name not in weights:
            raise KeyError(f"{name} 不是常量，无法折叠")
        arr = np.asarray(weights[name])
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.floating):
            return
        weights[name] = (arr.astype(np.float32) * np.float32(factor)).astype(arr.dtype)

    def insert_scale(tensor_name, factor, after_ops, tag):
        """在 tensor 后面插一个 Mul，输出改回原尺度。"""
        new_out = f"{tensor_name}__rs"
        wname = f"{new_out}_w"
        extra_ws[wname] = np.array([[[[factor]]]], dtype=np.float32)
        op = Op("Mul", f"range_mul_{len(ops)}", [tensor_name, wname], [new_out], {})
        after_ops.append(op)
        rep.inserted += 1
        return new_out

    # 先按拓扑顺序重写算子；需要"在某个张量后插 Mul"时，把消费端改名即可
    rename = {}      # 旧名 -> 实际读取的名字
    producers = {}
    for op in graph.ops:
        for o in op.outputs:
            producers[o] = op

    def real(name):
        return rename.get(name, name)

    pending = []     # (张量名, factor, 标签)，等算子全出来后再插

    for op in graph.topo():
        ins = [real(n) for n in op.inputs]
        new_op = Op(op.type, op.name, ins, list(op.outputs), dict(op.attrs))

        if op.type in FOLDABLE:
            w_idx = 1
            if len(op.inputs) > 1 and op.inputs[1] in graph.weights:
                s_in = s_of(op.inputs[0])
                s_out = s_of(op.outputs[0])
                ratio = s_out / s_in
                if ratio != 1.0:
                    const_mul(op.inputs[1], ratio)
                    rep.folded += 1
                if len(op.inputs) > 2 and op.inputs[2] in graph.weights:
                    if s_out != 1.0:
                        const_mul(op.inputs[2], s_out)
        elif op.type in SCALE_CONST:
            other = op.inputs[1] if len(op.inputs) > 1 else None
            if other is not None and other in graph.weights:
                s_a = s_of(op.inputs[0])
                s_out = s_of(op.outputs[0])
                factor = s_out / s_a if op.type == "Mul" else s_a / s_out
                if factor != 1.0:
                    const_mul(other, factor)
                    rep.folded += 1
            else:
                s_a = s_of(op.inputs[0])
                s_out = s_of(op.outputs[0])
                if s_a != s_out:
                    pending.append((op.outputs[0], s_out / s_a))
        elif op.type in NONLINEAR:
            pass
        else:
            # 透明算子 / 双输入同尺度：组内已保证同尺度，无需动作；
            # 若仍有尺度差（说明分组漏了），插 Mul 兜底
            acts = [n for n in op.inputs if n not in graph.weights]
            if acts:
                s_a = s_of(acts[0])
                s_out = s_of(op.outputs[0])
                if s_a != s_out:
                    pending.append((op.outputs[0], s_out / s_a))

        ops.append(new_op)

    # 处理"算子内部没法吸收"的尺度差：在输出后插 Mul
    if pending:
        by_out = {}
        for name, factor in pending:
            by_out.setdefault(name, []).append(factor)
        new_ops = []
        for op in ops:
            new_ops.append(op)
            for out in op.outputs:
                if out in by_out:
                    factor = by_out[out][0]
                    wname = f"{out}__rs_w"
                    extra_ws[wname] = np.array([[[[factor]]]], dtype=np.float32)
                    dst = f"{out}__rs"
                    new_ops.append(Op("Mul", f"range_mul_{len(new_ops)}", [out, wname],
                                      [dst], {}))
                    rep.inserted += 1
                    rename[out] = dst
        ops = new_ops
        # 图输出也要跟上
        fixed_outs = []
        for t in graph.outputs:
            n = rename.get(t.name, t.name)
            fixed_outs.append(Tensor(n, tuple(t.shape), t.dtype))
        graph = Graph(graph.name, list(graph.inputs), fixed_outs, list(graph.ops),
                      graph.weights, graph.shapes, graph.dtypes)

    weights.update(extra_ws)
    shapes = dict(graph.shapes)
    dtypes = dict(graph.dtypes)
    for name, arr in extra_ws.items():
        shapes[name] = tuple(np.shape(arr))
        dtypes[name] = "float32"

    outputs = []
    for t in graph.outputs:
        outputs.append(t)

    return Graph(f"{graph.name}/range", list(graph.inputs), outputs, ops, weights,
                 shapes, dtypes)


def balance(graph: Graph, feeds: dict, limit: float = DEFAULT_LIMIT):
    """一站式：校准 -> 规划 -> 重写。返回 (新图, 报告)。"""
    ranges = calibrate(graph, feeds)
    rep = plan(graph, ranges, limit)
    new_graph = rewrite(graph, rep)
    return new_graph, rep


def check_f16(graph: Graph, ranges: dict) -> dict:
    """把一个校准结果按 f16 阈值体检：返回 {张量: absmax} 里超标的那些。"""
    return {k: v for k, v in ranges.items() if v > F16_MAX}