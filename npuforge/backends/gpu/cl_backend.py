"""S7-2：把自研 OpenCL kernel 包成一个正式的 GPU 后端（`gpu_cl`）。

和 `gpu`（OV GPU plugin 封装）是**互斥的两条路**，不是叠加：
- `gpu`    : IR → OV plugin，算子全、性能是 OV 的水平
- `gpu_cl` : IR → 自研 kernel，算子少，但热点算子在 S7-1 里已对拍到 1.5–2× OV

priority 故意比 `gpu`(20) 小，这样在同时启用时调度器会优先选自研路径；
但默认 `Engine(enable=("npu","gpu","cpu"))` 不含它，S5/S6 的既有行为不受影响。
"""
import numpy as np

from .. import Backend, CompiledGraph
from ...cl import CL
from .cl_dev import DevExec
from .cl_ops import _OPS, ClExecutor, ClUnsupported


class ClCompiled(CompiledGraph):
    def __init__(self, graph, shapes=None, resident=True):
        super().__init__(
            backend="gpu_cl",
            handle=None,
            inputs=[t.name for t in graph.inputs],
            outputs=[t.name for t in graph.outputs],
            meta={"ops": len(graph), "path": "self-kernel",
                  "resident": bool(resident)},
        )
        self.graph = graph
        # resident=True 走显存常驻（默认）；False 保留逐算子主机来回，作为对照
        self.exec = DevExec(graph) if resident else ClExecutor(graph)

    def run(self, feeds):
        return self.exec.run(feeds)

    def close(self):
        try:
            self.exec.close()
        except Exception:
            pass


class ClGpuBackend(Backend):
    name = "gpu_cl"
    priority = 19
    # 认领范围 = 抢过来真的更快的算子。S7-1 判据里 MatMul/Gemm 是 OV 的 1.5–2×，
    # 其余（Conv/MaxPool 等）没达标或会让 OV 段碎成一片，一律不抢。
    CLAIM = ("MatMul", "Gemm")
    # 视图算子本身不算力，认领只会把段切碎；整图自研实验时才打开
    CLAIM_VIEWS = False
    # S7-18b：允许双动态 MatMul（attention 的 QK^T / attn@V），走通用 GEMM kernel
    DYN_GEMM = True
    # Conv 自研还没达标（stage2 3×3/64ch 0.66×，7×7×512 更差），默认让给 OV。
    ALLOW_CONV = False

    def __init__(self):
        self._cl = None
        self._probed = False
        self._g = None

    def attach(self, graph):
        """Engine.plan 在切分前把整图挂上来：supports() 需要看输出的 dtype。

        没有它就无法区分「Reshape 一个 fp32 激活」和「Reshape 一个 int64 形状张量」，
        后者属于形状运算链，必须整段留给 OV 做常量折叠。
        """
        self._g = graph

    # ---------- 能力 ----------
    def available(self):
        if not self._probed:
            self._probed = True
            try:
                self._cl = CL()
            except Exception:
                self._cl = None
        return self._cl is not None

    def supports(self, op):
        if op.type not in self.CLAIM:
            return False
        # 视图算子本身不算力，认领它只会把整段切成碎片（gpu_cl→gpu→gpu_cl），
        # 让它留在 OV 段里；gpu_cl 段内部照样能穿过视图（DevExec 直接改 shape）
        if op.type in ("Flatten", "Reshape", "Squeeze", "Unsqueeze"):
            return self.CLAIM_VIEWS
        if op.type == "Conv" and not self.ALLOW_CONV:
            return False
        if op.type in ("Conv", "MaxPool"):
            p = list(op.attrs.get("pads", [0, 0, 0, 0]))
            if not (p[0] == p[1] == p[2] == p[3]):
                return False
        if self._g is not None:
            try:
                # int64 张量是形状运算链（Shape/Mod/Slice…），必须整段留给 OV 做常量折叠
                if np.dtype(self._g.dtype_of(op.outputs[0])) != np.float32:
                    return False
                # QK^T 这种双激活 MatMul（权重非常量）走不了「权重常驻」的 kernel
                if (op.type in ("MatMul", "Gemm")
                        and op.inputs[1] not in self._g.weights
                        and not self.DYN_GEMM):
                    return False
            except Exception:
                return False
        return True

    def can_execute(self):
        return True

    def device_cost(self, op, shape):
        # 与 `gpu` 同口径（0.61 来自 S4 标定），方便 S5 的代价模型直接复用
        n = 1
        for d in (shape or ()): 
            n *= int(d)
        return 0.61 * max(n, 1)

    # ---------- 编译 ----------
    def compile(self, graph, shapes=None, **kw):
        missing = sorted({op.type for op in graph.ops if op.type not in _OPS})
        if missing:
            raise ClUnsupported(f"gpu_cl 不支持这些算子：{missing}")
        for op in graph.ops:
            if (op.type in ("MatMul", "Gemm") and op.inputs[1] not in graph.weights
                    and not self.DYN_GEMM):
                raise ClUnsupported(f"{op.type} {op.name} 的第二输入不是常量权重")
            if op.type == "Conv" and op.inputs[1] not in graph.weights:
                raise ClUnsupported(f"Conv {op.name} 的权重不是常量")
        return ClCompiled(graph, shapes)
