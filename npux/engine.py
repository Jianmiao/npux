"""引擎入口：注册后端、算覆盖率、切分、执行。

覆盖率是硬指标之一（算子覆盖 ≥95%），所以它是这里的一等公民。
"""

from .backends import Registry
from .schedule import partition


class MultiSegCompiled:
    """按 ExecPlan 把图切成若干段，各自编译，按序执行。

    段间只传张量：每段的输入是「段内不生产、也不在权重表里」的张量，
    输出是「被别的段消费、或本身就是图输出」的张量。跨设备的中间张量
    由上一段的 run() 结果直接喂给下一段，S5 会换成统一内存池。
    """

    def __init__(self, graph, plan, backend_map, shapes=None):
        from .ir import Graph, Tensor

        # 切分前必须折掉 Identity：它们不产生计算，但会撑出空段、并把权重名搅乱，
        # 让每个后续段把几十个权重当成段输入重新拷一遍（实测 bert 混合方案因此慢到 238 ms）
        graph = graph.fold_identity()
        self.graph = graph
        self.parts = []
        consumers = graph.consumers()
        out_names = {t.name for t in graph.outputs}
        all_shapes = dict(graph.shapes)
        if shapes:
            all_shapes.update({k: tuple(v) for k, v in shapes.items()})
        self.plan = plan

        for seg in plan.segments:
            backend = backend_map[seg.backend]
            produced = set()
            for op in seg.ops:
                produced.update(op.outputs)

            ins, seen = [], set()
            for op in seg.ops:
                for t in op.inputs:
                    if t in produced or t in seen or t in graph.weights:
                        continue
                    seen.add(t)
                    ins.append(Tensor(t, graph.shape_of(t), graph.dtype_of(t)))

            seg_op_names = {op.name for op in seg.ops}
            outs, seen_o = [], set()
            for op in seg.ops:
                for t in op.outputs:
                    if t in seen_o:
                        continue
                    cs = consumers.get(t, [])
                    if t in out_names or any(c not in seg_op_names for c in cs):
                        seen_o.add(t)
                        outs.append(Tensor(t, graph.shape_of(t), graph.dtype_of(t)))

            used = set()
            for op in seg.ops:
                used.update(op.inputs)
            sub = Graph(name=f"{graph.name}/{seg.name}", inputs=ins, outputs=outs,
                        ops=list(seg.ops),
                        weights={k: v for k, v in graph.weights.items() if k in used},
                        shapes=all_shapes, dtypes=graph.dtypes)
            self.parts.append((seg, backend.compile(sub, shapes=all_shapes)))

    @property
    def segment_summary(self):
        return self.plan.summary()

    def run(self, feeds: dict) -> dict:
        vals = {}
        for t in self.graph.inputs:
            if t.name not in feeds:
                raise KeyError(f"缺少输入 {t.name}")
            vals[t.name] = feeds[t.name]
        for seg, cg in self.parts:
            fin = {k: vals[k] for k in cg.inputs}
            vals.update(cg.run(fin))
        return {t.name: vals[t.name] for t in self.graph.outputs}

    def close(self):
        for _, cg in self.parts:
            try:
                cg.close()
            except Exception:
                pass


class Engine:
    def __init__(self, enable=("npu", "cpu")):
        self.registry = Registry()
        self._load_backends(enable)
        self._compiled = {}

    def _load_backends(self, enable):
        for name in enable:
            try:
                if name == "zero":
                    from .zero_runtime import ZeroCompileBackend
                    backend = ZeroCompileBackend()
                elif name == "cpu":
                    from .backends.cpu import CpuBackend
                    backend = CpuBackend()
                elif name == "npu":
                    from .backends.npu import NpuBackend
                    backend = NpuBackend()
                else:
                    continue
                self.registry.register(backend)
            except Exception:
                pass

    # ---------- 能力 ----------
    def coverage(self, graph) -> dict:
        """算子覆盖率。

        两个口径必须分开看：
          union_ratio      —— 所有可用后端 supports() 的并集（声明能力）
          executable_ratio —— 只算 compile() 真的实现了的后端（实际能跑）

        Npu 的 compile 还是 NotImplementedError 时，后者才是诚实的数字。
        """
        total = len(graph)
        ops = graph.topo()
        per = {}
        supported = set()
        runnable = [b for b in self.registry.available() if b.can_execute()]
        for b in self.registry.all():
            hit = [op for op in ops if b.supports(op)]
            supported |= {op.type for op in hit}
            per[b.name] = {
                "available": b.available(),
                "can_execute": b.can_execute(),
                "types": len({op.type for op in hit}),
                "ratio": round(len(hit) / total, 4) if total else 1.0,
            }
        union_hits = [op for op in ops if any(b.supports(op) for b in self.registry.available())]
        exec_hits = [op for op in ops if any(b.supports(op) for b in runnable)]
        return {
            "total_ops": total,
            "union_ops": len(union_hits),
            "union_ratio": round(len(union_hits) / total, 4) if total else 1.0,
            "executable_ops": len(exec_hits),
            "executable_ratio": round(len(exec_hits) / total, 4) if total else 1.0,
            "executable_backends": [b.name for b in runnable],
            "unsupported": sorted({op.type for op in ops
                                   if not any(b.supports(op) for b in self.registry.available())}),
            "per_backend": per,
        }

    def plan(self, graph, shapes=None):
        graph = graph.fold_identity()
        avail = self.registry.available()
        return partition(graph, avail, shapes)

    def backends(self):
        return [(b.name, b.available()) for b in self.registry.all()]

    # ---------- 执行 ----------
    def compile(self, graph, shapes=None):
        from .backends.cpu import CpuCompiled

        plan = self.plan(graph, shapes)
        if len(plan.segments) == 1 and plan.segments[0].backend == "cpu":
            return CpuCompiled(graph, shapes or {})
        backend_map = {b.name: b for b in self.registry.available()}
        if len(plan.segments) == 1 and plan.segments[0].backend == "zero":
            folded = graph.fold_identity()
            return backend_map["zero"].compile(folded, shapes=shapes)
        return MultiSegCompiled(graph, plan, backend_map, shapes)

    def run(self, graph, feeds: dict) -> dict:
        compiled = self._compiled.get(graph.name)
        if compiled is None:
            compiled = self.compile(graph)
            self._compiled[graph.name] = compiled
        return compiled.run(feeds)
