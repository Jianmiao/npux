"""ONNX -> npux.ir 前端。

只用 onnx 库读 protobuf，不依赖 onnxruntime。
设计取舍：
- 只接受完全静态的图（Meteor Lake NPU 的硬约束，动态维在外层用 bucketing 解决）
- initializer 一律收进 graph.weights，节点输入里的常量不再单独成边
- 属性统一转成 python dict，执行器按算子名查表
"""

import os

import numpy as np
import onnx
from onnx import numpy_helper

from ..ir import DTYPES, Graph, GraphBuilder, Op

# ONNX TensorProto 数据类型 -> 我们的 dtype 名
ONNX_DTYPE = {
    1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32",
    7: "int64", 9: "bool", 10: "float16", 11: "float64", 12: "uint32", 13: "uint64",
    16: "bfloat16",
}


def _dtype_name(tp) -> str:
    return ONNX_DTYPE.get(int(tp), "float32")


def _attr_to_py(attr):
    """把一个 AttributeProto 转成 python 值。"""
    from onnx import AttributeProto as AP

    t = attr.type
    if t == AP.FLOAT:
        return float(attr.f)
    if t == AP.INT:
        return int(attr.i)
    if t == AP.STRING:
        return attr.s.decode("utf-8", "replace")
    if t == AP.FLOATS:
        return [float(x) for x in attr.floats]
    if t == AP.INTS:
        return [int(x) for x in attr.ints]
    if t == AP.STRINGS:
        return [x.decode("utf-8", "replace") for x in attr.strings]
    if t == AP.TENSOR:
        return numpy_helper.to_array(attr.t)
    return None


class OnnxFrontend:
    name = "onnx"

    def can_load(self, path: str) -> bool:
        return path.lower().endswith(".onnx")

    # ------------------------------------------------------------------
    def load(self, path: str, fold=True) -> Graph:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return self.load_proto(onnx.load(path), name=os.path.basename(path), fold=fold)

    def load_proto(self, model, name: str = "<memory>", fold=True) -> Graph:
        """直接吃 ONNX ModelProto。

        骨架 + 内存里现填权重之后不必落盘：图结构只有几 KB，权重本来就要进
        编译器，多写一个 200 MB 的临时文件纯属浪费。
        """
        if not model.ir_version:
            raise ValueError("ONNX 文件缺少 ir_version")

        # 没有 value_info 就补一次 shape inference，后面按名字查维度要用
        try:
            model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
        except Exception:
            pass

        g = model.graph

        # ---- 权重 ----
        weights = {}
        const_names = set()
        initializer_names = {init.name for init in g.initializer}
        for init in g.initializer:
            arr = numpy_helper.to_array(init)
            if arr.dtype == np.float64:
                arr = arr.astype(np.float32)
            weights[init.name] = arr
            const_names.add(init.name)

        # Constant 节点也折进权重
        for node in g.node:
            if node.op_type == "Constant":
                for a in node.attribute:
                    if a.name == "value":
                        weights[node.output[0]] = numpy_helper.to_array(a.t)
                        const_names.add(node.output[0])

        # ---- shape 表 ----
        shapes = {}
        # 权重（initializer / Constant）的形状也要进表，否则 Einsum 等重写算子
        # 拿不到常量操作数的 rank，会误判维数不符
        for wname, warr in weights.items():
            shapes[wname] = tuple(np.asarray(warr).shape)
        dtypes = {}
        for vi in list(g.input) + list(g.value_info) + list(g.output):
            if not vi.type.HasField("tensor_type"):
                continue
            tt = vi.type.tensor_type
            dims = []
            for d in tt.shape.dim:
                dims.append(d.dim_value if d.HasField("dim_value") else -1)
            shapes[vi.name] = tuple(dims)
            dtypes[vi.name] = _dtype_name(tt.elem_type)

        # ---- 图输入（排除 initializer）----
        builder = GraphBuilder(name)
        input_names = []
        for vi in g.input:
            if vi.name in const_names:
                continue
            shape = shapes.get(vi.name)
            dt = dtypes.get(vi.name, "float32")
            if not shape or any(d <= 0 for d in shape):
                raise ValueError(
                    f"输入 {vi.name} 的 shape 不是完全静态: {shape}；"
                    "Meteor Lake NPU 不支持动态 shape，请先用 bucketing 固化"
                )
            builder.add_input(vi.name, shape, dt)
            input_names.append(vi.name)

        # ---- 节点 ----
        from .rewrite import RewriteError, decompose_einsum
        from .rnn import RnnRewriteError, decompose_rnn
        new_shapes: dict = {}
        rewrite_meta: dict = {"einsum_decomposed": 0, "einsum_failed": 0, "rnn_decomposed": 0, "rnn_failed": 0}

        def _shape_of(t):
            if t in new_shapes:
                return new_shapes[t]
            return shapes.get(t, ())

        for node in g.node:
            if node.op_type in ("Constant",):
                continue
            attrs = {a.name: _attr_to_py(a) for a in node.attribute}
            ins = [n for n in node.input if n]
            outs = [n for n in node.output if n]
            op = Op(type=node.op_type, name=node.name or f"{node.op_type}_{len(builder.ops)}",
                    inputs=ins, outputs=outs, attrs=attrs)

            if node.op_type == "Einsum":
                # NPU 端没有 Einsum 层，先拆成 Transpose/Reshape/MatMul/ReduceSum。
                # 拆不动的直接抛出，让覆盖率报告记成 frontend_blocked，而不是静默出错。
                try:
                    sub, sub_shapes = decompose_einsum(op, _shape_of)
                except RewriteError:
                    rewrite_meta["einsum_failed"] += 1
                    raise
                builder.ops.extend(sub)
                new_shapes.update(sub_shapes)
                rewrite_meta["einsum_decomposed"] += 1
                continue
            if node.op_type in ("LSTM", "GRU"):
                # vpux 没有原生循环层，按时间步展开成 MatMul + 激活（见 rnn.py）
                try:
                    sub, sub_shapes = decompose_rnn(op, _shape_of, weights, new_shapes)
                except RnnRewriteError:
                    rewrite_meta["rnn_failed"] += 1
                    raise
                builder.ops.extend(sub)
                new_shapes.update(sub_shapes)
                rewrite_meta["rnn_decomposed"] += 1
                continue
            builder.ops.append(op)

        # 重写产生的中间张量形状（Transpose/Reshape/MatMul/ReduceSum 都知道输出形状）
        shapes.update(new_shapes)

        # NPU 的 IO 不吃 int64（实测输出是 f16 内容的假数据），但 i32 完全正常。
        # 索引类张量用 i32 语义无差，所以图内统一降位，边界由 loader 转回 int64。
        i64_tensors = sorted(t for t, d in dtypes.items() if d == "int64")
        for t in i64_tensors:
            dtypes[t] = "int32"
        # 图边界 Tensor 自己还挂着 int64，IR 导出会照它的 dtype 写 i64 端口；
        # 只改 dtypes 表不够（GPT-2 的 input_ids 就是被写成 i64 再被编译器
        # 降成 f16，Gather 索引全错）。边界对象必须同步降位。
        for coll in (builder.inputs, builder.outputs):
            for idx, t in enumerate(coll):
                if dtypes.get(t.name) == "int32" and t.dtype != "int32":
                    coll[idx] = type(t)(t.name, t.shape, "int32")

        # ---- 静态形状传播（S7-18c）----
        # infer_shapes 在 attention 的 mask 链上会把张量记成标量 `()`（真实是 5 维），
        # 这种假记录必须先删掉，否则按它算下去整条链都错位。DevExec 按 shape 分配显存，
        # 缺一个就 KeyError。
        from .shapes import propagate
        keep = set(input_names) | {vi.name for vi in g.output}
        # 只丢掉「空元组」这种确定无效的记录；带 -1 的先留着（OV 侧还要按它做 bucketing），
        # 别为了修一条链把别的模型带坏。整数标量（Gather 取 Shape 的一维、Size 输出）
        # 的 `()` 是真实语义，不能当垃圾删，否则 Range/Reshape 链会整条断掉。
        junk = [k for k, v in shapes.items() if k not in keep and not v
                and dtypes.get(k) not in ("int32", "int64", "bool")]
        for k in junk:
            shapes.pop(k, None)
        n_fill = 0
        for _ in range(3):        # 迭代几轮，上游补齐后下游才能算
            got = propagate(builder.ops, shapes, weights, dtypes)
            n_fill += got
            if not got:
                break
        self._shape_junk = len(junk)
        self._propagated = n_fill

        # ---- 图输出 ----
        for vi in g.output:
            shape = shapes.get(vi.name, ())
            dt = dtypes.get(vi.name, "float32")
            dt = "float32" if dt == "float64" else dt
            builder.add_output(vi.name, shape, dt)

        builder.weights = {k: v for k, v in weights.items()
                           if k not in input_names}
        # 中间张量的 shape/dtype 整表交给 IR，导出 OpenVINO IR 时每个 port 都要写 dims
        builder.set_shapes({k: v for k, v in shapes.items() if v is not None},
                           {k: ("float32" if v == "float64" else v) for k, v in dtypes.items()})

        graph = builder.build()
        graph.meta = {
            "source": name if name == "<memory>" else os.path.abspath(name),
            "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in model.opset_import],
            "ir_version": model.ir_version,
            "producer": f"{model.producer_name} {model.producer_version}".strip(),
            "n_initializers": len(weights),
            "shape_junk": len(junk),
            "einsum_decomposed": rewrite_meta["einsum_decomposed"],
            "rnn_decomposed": rewrite_meta["rnn_decomposed"],
            "int64_downcast": i64_tensors,
            "shape_filled": n_fill,
        }
        # S7-17：静态折叠。位置编码那套常量算术（Shape/Gather/Concat/Mod/Cast…）
        # 每个 transformer 模型约 200 个节点，全部在这一步算成常量。
        if fold:
            from ..ir.fold import fold_static
            folded, left = fold_static(graph)
            # 折叠会把「动态 shape 输入」变成常量（例如 Reshape 的目标来自一条
            # Shape/Concat 链），折叠前推不出来的形状，折叠后就能算。所以这里必须再推一遍。
            from .shapes import propagate as _prop
            for _ in range(3):
                if not _prop(graph.ops, graph.shapes, graph.weights, graph.dtypes):
                    break
            graph.meta["folded_ops"] = folded
            graph.meta["ops_after_fold"] = left
        else:
            graph.meta["folded_ops"] = 0
            graph.meta["ops_after_fold"] = len(graph.ops)
        # Constant 节点/静态折叠产生的权重是编译期常量（reshape shape、clip min/max 等），
        # 不能抽成动态权重池输入；标记出来供通用导出器保留在 IR 常量表里。
        # 只把小型/非浮点的编译期常量留在 IR 常量表；大浮点权重交给导出器
        # 抽进 weights.bin 动态权重池，避免 base64 JSON 膨胀。
        constant_weights = []
        for k, v in graph.weights.items():
            if k in initializer_names:
                continue
            arr = np.asarray(v)
            if not np.issubdtype(arr.dtype, np.floating):
                constant_weights.append(k)
            elif arr.size <= 65536:
                constant_weights.append(k)
        graph.meta["constant_weights"] = sorted(constant_weights)
        return graph


def summarize(graph) -> dict:
    """按算子类型统计节点数，用来算覆盖率分母。"""
    from collections import Counter

    c = Counter(op.type for op in graph.ops)
    return {
        "nodes": len(graph.ops),
        "types": len(c),
        "by_type": dict(sorted(c.items(), key=lambda kv: -kv[1])),
        "weights_mb": round(sum(v.nbytes for v in graph.weights.values()) / 1e6, 1)
        if graph.weights else 0.0,
    }
