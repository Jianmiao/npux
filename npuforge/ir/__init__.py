"""图的中间表示（IR）。

设计原则：
- 与 ONNX 解耦，前端负责把 ONNX 翻译成这里的结构
- shape 全部静态（Meteor Lake NPU 不支持动态 shape，由 bucketing 在外层解决）
- 权重单独存放，便于做「权重外置」和执行器复用
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

DTYPES = {
    "float32": np.float32,
    "float16": np.float16,
    "bfloat16": np.float16,  # 暂以 f16 承载
    "int8": np.int8,
    "uint8": np.uint8,
    "int32": np.int32,
    "int64": np.int64,
}


@dataclass(frozen=True)
class Tensor:
    """图上的一个张量。shape 必须完全静态。"""

    name: str
    shape: tuple
    dtype: str = "float16"

    @property
    def size(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        return self.size * np.dtype(DTYPES[self.dtype]).itemsize


@dataclass
class Op:
    """一个算子实例。inputs/outputs 是张量名。"""

    type: str
    name: str
    inputs: list
    outputs: list
    attrs: dict = field(default_factory=dict)

    def __repr__(self):
        return f"Op({self.type}, {self.name}, {self.inputs}->{self.outputs})"


@dataclass
class Graph:
    """一张完整的静态图。"""

    name: str
    inputs: list
    outputs: list
    ops: list
    weights: dict = field(default_factory=dict)
    # 张量名 -> shape / dtype。导出 IR 时每个 port 都要写 dims，
    # 只靠 inputs/outputs 拿不到中间张量的维度，所以由前端整表填进来。
    shapes: dict = field(default_factory=dict)
    dtypes: dict = field(default_factory=dict)

    def tensor_map(self) -> dict:
        """张量名 -> Tensor，含中间张量。"""
        m = {t.name: t for t in self.inputs}
        m.update({t.name: t for t in self.outputs})
        m.update({k: v for k, v in self.weights.items() if isinstance(v, Tensor)})
        return m

    def shape_of(self, name: str) -> tuple:
        s = self.shapes.get(name)
        if name in self.shapes and s is not None:
            return tuple(s)
        t = self.tensor_map().get(name)
        if t is not None:
            return tuple(t.shape)
        raise KeyError(f"张量 {name} 没有 shape 记录")

    def dtype_of(self, name: str) -> str:
        return self.dtypes.get(name, "float32")

    def topo(self) -> list:
        """已按插入顺序拓扑排序的算子表（前端保证插入顺序合法）。"""
        return list(self.ops)

    def consumers(self) -> dict:
        """张量名 -> 消费它的算子名列表。"""
        out = {}
        for op in self.ops:
            for t in op.inputs:
                out.setdefault(t, []).append(op.name)
        return out

    def fold_identity(self) -> "Graph":
        """折掉 Identity 别名，返回新图（没有 Identity 时返回自身）。

        ONNX 导出器常把权重包一层 Identity 换名字（`onnx::MatMul_2050` 变成
        `onnx::MatMul_2501`）。这些算子不产生任何计算，但留在算子表里会出两个坑：
          - 按算子索引切分时，它们会聚成一整段空图，编译开销却是全图级别
          - 权重名和算子实际读的名字对不上，切段时每个权重都会被当成段输入重新拷一遍

        Identity 的输出如果本身就是图输出，则保留原名（把输入名重定向到它）。
        """
        alias = {op.outputs[0]: op.inputs[0] for op in self.ops
                 if op.type == "Identity" and len(op.inputs) == 1 and op.outputs}
        if not alias:
            return self

        def res(name):
            seen = set()
            while name in alias and name not in seen:
                seen.add(name)
                name = alias[name]
            return name

        weights = dict(self.weights)
        for k, v in alias.items():
            if v in self.weights:
                weights.setdefault(k, self.weights[v])

        ops = [Op(op.type, op.name, [res(i) for i in op.inputs], list(op.outputs),
                  dict(op.attrs))
               for op in self.ops if op.type != "Identity"]

        shapes = dict(self.shapes)
        for k, v in alias.items():
            if v in self.shapes:
                shapes.setdefault(k, self.shapes[v])

        produced = {o for op in ops for o in op.outputs}
        outputs = []
        for t in self.outputs:
            n = res(t.name)
            if n not in produced:
                n = t.name
            shapes.setdefault(n, tuple(t.shape))
            outputs.append(Tensor(n, tuple(t.shape), t.dtype))

        return Graph(f"{self.name}/folded", list(self.inputs), outputs, ops, weights,
                     shapes, dict(self.dtypes))

    def __len__(self):
        return len(self.ops)


class GraphBuilder:
    """顺序构图辅助，前端用它把算子串起来。"""

    def __init__(self, name: str):
        self.name = name
        self.ops = []
        self.inputs = []
        self.outputs = []
        self.weights = {}
        self.shapes = {}
        self.dtypes = {}
        self._counter = 0

    def set_shape(self, name: str, shape, dtype=None):
        """登记一个张量的 shape / dtype（中间张量也要登记）。"""
        self.shapes[name] = tuple(shape)
        if dtype:
            self.dtypes[name] = dtype

    def set_shapes(self, shapes: dict, dtypes: dict = None):
        self.shapes.update({k: tuple(v) for k, v in shapes.items()})
        if dtypes:
            self.dtypes.update(dtypes)

    def add_input(self, name: str, shape, dtype="float16") -> Tensor:
        t = Tensor(name, tuple(shape), dtype)
        self.inputs.append(t)
        self.set_shape(name, t.shape, dtype)
        return t

    def add_weight(self, name: str, array: np.ndarray) -> Tensor:
        self.weights[name] = array
        t = Tensor(name, tuple(array.shape), str(array.dtype))
        self.set_shape(name, t.shape, str(array.dtype))
        return t

    def add_op(self, type_: str, inputs, outputs=None, name=None, **attrs) -> list:
        name = name or f"{type_.lower()}_{self._counter}"
        self._counter += 1
        outs = outputs or [f"{name}_out"]
        self.ops.append(Op(type_, name, list(inputs), list(outs), attrs))
        return outs

    def add_output(self, name: str, shape, dtype="float16") -> Tensor:
        t = Tensor(name, tuple(shape), dtype)
        self.outputs.append(t)
        self.set_shape(name, t.shape, dtype)
        return t

    def build(self) -> Graph:
        return Graph(self.name, self.inputs, self.outputs, self.ops, self.weights,
                     self.shapes, self.dtypes)
