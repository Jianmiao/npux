"""后端抽象。

一个后端负责两件事：
  1. 声明自己支持哪些算子（决定切分器怎么切）
  2. 把一段子图编译成可执行对象并跑起来

三个实现：npu（VCL + Level Zero）、gpu（先封装 OpenVINO GPU plugin，后换自研 OpenCL）、
cpu（numpy / OpenVINO CPU plugin）。
"""

from abc import ABC, abstractmethod


class CompiledGraph:
    """编译产物。持有执行句柄与 IO 描述。"""

    def __init__(self, backend: str, handle, inputs, outputs, meta=None):
        self.backend = backend
        self.handle = handle
        self.inputs = inputs
        self.outputs = outputs
        self.meta = meta or {}

    def run(self, feeds: dict) -> dict:
        raise NotImplementedError

    def close(self):
        pass


class Backend(ABC):
    name = "base"
    priority = 100

    @abstractmethod
    def available(self) -> bool:
        """运行时是否可用（驱动/库缺失时为 False）。"""

    @abstractmethod
    def supports(self, op) -> bool:
        """是否支持该算子（含属性与 shape 约束）。"""

    @abstractmethod
    def compile(self, graph, shapes: dict) -> CompiledGraph:
        """把子图编译成可执行对象。"""

    def can_execute(self) -> bool:
        """是否真的能跑起来（compile 已实现）。

        supports() 只是白名单声明，不代表编译链路通了。覆盖率如果只按
        supports() 算并集，会把「登记在册」误算成「可执行」。
        """
        return False

    def device_cost(self, op, shape) -> float:
        """估算代价，供调度器排序。默认按输出元素数计。"""
        n = 1
        for d in shape:
            n *= d
        return float(n)

    def coverage(self, graph) -> float:
        """该图被本后端完整覆盖的比例。"""
        if not len(graph):
            return 1.0
        hit = sum(1 for op in graph.topo() if self.supports(op))
        return hit / len(graph)


class Registry:
    """后端注册表。"""

    def __init__(self):
        self._items = {}

    def register(self, backend: Backend):
        self._items[backend.name] = backend
        return backend

    def get(self, name: str):
        return self._items.get(name)

    def all(self) -> list:
        return sorted(self._items.values(), key=lambda b: b.priority)

    def available(self) -> list:
        return [b for b in self.all() if b.available()]

    def __contains__(self, name):
        return name in self._items

    def __len__(self):
        return len(self._items)


registry = Registry()
