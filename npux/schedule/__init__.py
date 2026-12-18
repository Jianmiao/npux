"""切分与调度。

S2 先做贪心切分，S5 再上代价模型 + 流水线重叠。

切分的硬约束来自 S0-2：
  跨设备的中间张量必须放在 NPU 分配的池里，否则 NPU 端拒绝绑定。
"""

from dataclasses import dataclass, field


@dataclass
class Segment:
    """一段连续算子，整体交给一个后端。"""

    backend: str
    ops: list
    index: int = 0

    @property
    def name(self):
        return f"seg{self.index}_{self.backend}_{len(self.ops)}ops"

    def __len__(self):
        return len(self.ops)


@dataclass
class ExecPlan:
    segments: list = field(default_factory=list)
    predicted_us: float = 0.0
    assignment: list = field(default_factory=list)

    def summary(self) -> str:
        return " -> ".join(f"{s.backend}({len(s)})" for s in self.segments)

    @property
    def cross_device_edges(self) -> int:
        return max(0, len(self.segments) - 1)


def partition(graph, backends, shapes=None) -> ExecPlan:
    """贪心切分：每个算子选优先级最高且支持的可用后端，相邻同后端合并。

    backends: 已按优先级排好序的 Backend 列表。
    """
    if not backends:
        raise RuntimeError("没有可用后端")

    plan = ExecPlan()
    cur = None
    for op in graph.topo():
        chosen = None
        for b in backends:
            if b.supports(op):
                chosen = b
                break
        if chosen is None:
            raise RuntimeError(f"没有后端支持算子 {op.type}（{op.name}）")

        if cur is not None and cur.backend == chosen.name:
            cur.ops.append(op)
        else:
            cur = Segment(backend=chosen.name, ops=[op], index=len(plan.segments))
            plan.segments.append(cur)
    return plan


def partition_cost(graph, cost, model, devices=None, backend_map=None) -> ExecPlan:
    """按代价模型做 DP 最优切分。

    决策单位是标定时的 chunk（8 段），不是单个算子 —— 标定数据只有 chunk 粒度，
    在它下面再细分没有任何信息支撑。DP 状态是 (chunk, 当前设备)，转移时跨设备加一次
    切换开销。

    只有一段时不成段（会浪费融合），所以 DP 允许「全选同一设备」并把它作为默认解。
    """
    from .cost import DEVICES

    devices = [d for d in (devices or DEVICES) if d in cost.scaled(model)]
    if backend_map is not None:
        devices = [d for d in devices if d in backend_map]
    if not devices:
        raise RuntimeError(f"{model} 没有可用的代价数据")

    n_chunks = cost.chunks(model)
    # dp[c][d] = 前 c 个 chunk 做完、且第 c-1 个 chunk 落在设备 d 上的最小代价
    INF = float("inf")
    dp = [[INF] * len(devices) for _ in range(n_chunks)]
    back = [[-1] * len(devices) for _ in range(n_chunks)]
    for j, d in enumerate(devices):
        dp[0][j] = cost.chunk_cost(model, 0, d)
    for c in range(1, n_chunks):
        for j, d in enumerate(devices):
            base = cost.chunk_cost(model, c, d)
            if base == INF:
                continue
            best, bi = INF, -1
            for pj, pd in enumerate(devices):
                if dp[c - 1][pj] == INF:
                    continue
                # 一次设备切换 = 一次跨设备拷贝 + 一次段边界开销（P4-1）
                v = dp[c - 1][pj] + base + ((cost.transfer_us + getattr(cost, "boundary_us", 0.0))
                                            if pd != d else 0.0)
                if v < best:
                    best, bi = v, pj
            dp[c][j] = best
            back[c][j] = bi

    last = min(range(len(devices)), key=lambda j: dp[-1][j])
    if dp[-1][last] == INF:
        raise RuntimeError(f"{model} 代价表不可用")

    assign = [None] * n_chunks
    cur = last
    for c in range(n_chunks - 1, -1, -1):
        assign[c] = devices[cur]
        cur = back[c][cur]

    ops = graph.topo()
    n = len(ops)
    plan = ExecPlan()
    cur_seg = None
    for i, op in enumerate(ops):
        dev = assign[cost.chunk_of(i, n, n_chunks)]
        if cur_seg is not None and cur_seg.backend == dev:
            cur_seg.ops.append(op)
        else:
            cur_seg = Segment(backend=dev, ops=[op], index=len(plan.segments))
            plan.segments.append(cur_seg)
    plan.predicted_us = round(cost.predict(model, assign), 1)
    plan.assignment = list(assign)
    return plan
