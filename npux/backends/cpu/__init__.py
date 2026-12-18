"""CPU 后端。

S1 先用 numpy 做参考实现（慢但绝对正确，充当对拍基准），
当前走自研 numpy/torch 执行器；不依赖 OpenVINO / ONNX Runtime。
"""

import numpy as np

from ...backends import Backend, CompiledGraph
from ...ir import DTYPES
from .executor import OPS as NUMPY_OPS  # 覆盖率口径直接取执行器已实现的算子，避免两处维护


class CpuCompiled(CompiledGraph):
    """编译期把拓扑序、算子实现和常量表全部固化。

    run() 里不再重算图结构：原实现每次调用都跑一遍 graph.topo() 并重建
    整个 vals 字典，小模型上这部分固定开销比真正的计算还大。
    """

    def __init__(self, graph, shapes, meta=None):
        cf = (getattr(graph, "meta", None) or {}).get("control_flow")
        if cf and cf.get("ops"):
            from ...frontend.onnx_frontend import ControlFlowNotSupportedError
            raise ControlFlowNotSupportedError(cf["ops"])
        # 端口名要如实带上：整图 CPU 执行时没人看，但多段混合执行要靠它
        # 判断这一段的出入边界（engine.MultiSegCompiled 按 inputs/outputs 传值）。
        super().__init__("cpu", None,
                         [t.name for t in graph.inputs],
                         [t.name for t in graph.outputs], meta)
        self.shapes = shapes
        self._plan = []
        for node in graph.topo():
            fn = NUMPY_OPS.get(node.type)
            if fn is None:
                raise NotImplementedError(
                    f"numpy 执行器未实现算子 {node.type}（节点 {node.name}）")
            self._plan.append((node, fn))
        self._consts = {k: (np.asarray(v) if hasattr(v, "shape") else v)
                        for k, v in graph.weights.items()}
        self._out_names = [t.name for t in graph.outputs]

    def run(self, feeds: dict, return_all: bool = False) -> dict:
        """return_all=True 时把全部中间张量也返回（标定段代价要喂整型中间值）。"""
        vals = dict(self._consts)  # 浅拷贝：复制的是引用，不复制张量数据
        vals.update({k: np.asarray(v) for k, v in feeds.items()})
        for node, fn in self._plan:
            vals.update(fn(node, vals))
        if return_all:
            return vals
        return {n: vals[n] for n in self._out_names}


class CpuBackend(Backend):
    name = "cpu"
    priority = 90

    def available(self) -> bool:
        return True

    def can_execute(self) -> bool:
        return True

    def supports(self, op) -> bool:
        return op.type in NUMPY_OPS

    def compile(self, graph, shapes: dict) -> CompiledGraph:
        return CpuCompiled(graph, shapes)

    def device_cost(self, op, shape):
        # CPU 5 TOPS，相对 NPU 约 0.45×，标定前先按 3 计以体现劣势
        return 3.0 * super().device_cost(op, shape)
