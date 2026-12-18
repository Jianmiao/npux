"""段级代价模型（S5）。

标定数据来自 `bench/s5_cost_model.json`：每个模型按拓扑序等分 8 段，每段在三端各测
30 次取中位数，另有整图三端实测做锚点。

为什么必须用锚点缩放：段级测量天然高估。把图切成 8 段，每段都要单独编译、单独提交、
算子融合全没了，所以段和远大于整图（resnet18 GPU 段和 7.08 ms，整图只有 1.26 ms）。
直接拿段和做切分决策，会得出「切得越碎越慢」的结论，而那只是测量方式造成的。

缩放方式：每台设备的段代价等比缩到整图实测
    factor_d = full_us_d / sum_i(raw_us_i,d)
    cost_i,d = raw_us_i,d * factor_d
缩放后 sum_i(cost_i,d) == full_us_d，于是「全选同一台设备」的预测值正好等于实测值，
混合方案才有可比性。

跨设备代价：S0-2 已经证明 NPU 侧 zeMemAllocHost 分配的内存 GPU/CPU 能直接读写（单向
零拷贝），所以这里只算一次设备切换的固定开销，不含数据搬运。
"""

import json
import os

_DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "bench", "s5_cost_model.json")
DEVICES = ("gpu", "npu", "cpu")


class CostModel:
    """段级代价表。"""

    def __init__(self, data, transfer_us=700.0, segment_overhead_us=None, boundary_us=2000.0):
        self.data = data
        self.transfer_us = float(transfer_us)
        # 段边界开销（P4-1）：从 S5 多段方案实测反推，默认取 bench/p4_boundary.json
        self.boundary_us = float(boundary_us)
        self._scaled = {}
        # 段边界开销：多切一段要付的固定成本（编译/提交/失去融合）。
        # 不给就按 S5 实测反推：每个设备 8 段实测和与整图之差 / (8-1)。
        if segment_overhead_us is None:
            self.segment_overhead_us = self._fit_overhead()
        else:
            self.segment_overhead_us = ({k: float(v) for k, v in segment_overhead_us.items()}
                                        if isinstance(segment_overhead_us, dict)
                                        else {d: float(segment_overhead_us) for d in DEVICES})

    def _fit_overhead(self) -> dict:
        """用 S5 的「8 段实测和 vs 整图实测」反推每设备每段固定开销。"""
        out = {}
        for dev in DEVICES:
            vals = []
            for m, rec in self.data["models"].items():
                segs = rec.get("segments") or []
                key = f"{dev}_us"
                if not segs or key not in segs[0]:
                    continue
                s8 = sum(float(x.get(key) or 0.0) for x in segs)
                full = self.full_us(m, dev)
                if s8 > 0 and full != float("inf"):
                    vals.append((s8 - full) / max(1, len(segs) - 1))
            if vals:
                vals.sort()
                out[dev] = round(vals[len(vals) // 2], 1)
        return out

    def overhead(self, dev) -> float:
        return float(self.segment_overhead_us.get(dev, 0.0))

    def overhead_model(self, model, dev) -> float:
        """按单个模型反推的段边界开销（比全局中位数更贴，P4 曲线用这个）。

        负值（CPU 分段反而更快）按 0 处理，并在文档里如实标注。
        """
        rec = self.data["models"].get(model) or {}
        segs = rec.get("segments") or []
        key = f"{dev}_us"
        if segs and key in segs[0]:
            s8 = sum(float(x.get(key) or 0.0) for x in segs)
            full = self.full_us(model, dev)
            if s8 > 0 and full != float("inf"):
                return max(0.0, (s8 - full) / max(1, len(segs) - 1))
        return max(0.0, self.overhead(dev))

    @classmethod
    def load(cls, path=None, transfer_us=700.0):
        p = path or _DEFAULT_PATH
        with open(os.path.abspath(p), encoding="utf-8") as f:
            data = json.load(f)
        boundary = 2000.0
        bdir = os.path.dirname(os.path.abspath(p))
        for cand in (os.path.join(bdir, "p4_boundary.json"),
                     os.path.join(bdir, "..", "p4_boundary.json")):
            if os.path.exists(cand):
                try:
                    boundary = float(json.load(open(cand, encoding="utf-8"))["boundary_us"])
                except Exception:  # noqa: BLE001
                    pass
                break
        return cls(data, transfer_us, boundary_us=boundary)

    # ---------- 基本查询 ----------
    def models(self) -> list:
        return sorted(self.data["models"])

    def has(self, model) -> bool:
        return model in self.data["models"]

    def chunks(self, model) -> int:
        return len(self.data["models"][model]["segments"])

    def full_us(self, model, dev) -> float:
        v = self.data["models"][model]["full_us"].get(dev)
        return float(v) if isinstance(v, (int, float)) else float("inf")

    def best_single(self, model):
        """单设备最好成绩：(dev, us)。"""
        cand = [(d, self.full_us(model, d)) for d in DEVICES if self.has(model)]
        cand = [(d, t) for d, t in cand if t != float("inf")]
        return min(cand, key=lambda x: x[1])

    # ---------- 缩放后的段代价 ----------
    def scaled(self, model) -> dict:
        """{dev: [每段 us]}，已缩放到整图实测。"""
        if model in self._scaled:
            return self._scaled[model]
        rec = self.data["models"][model]
        segs = [s for s in rec["segments"] if "skipped" not in s]
        out = {}
        for d in DEVICES:
            raw = [float(s[f"{d}_us"]) if isinstance(s.get(f"{d}_us"), (int, float)) else None
                   for s in segs]
            known = [x for x in raw if x is not None]
            if not known:
                continue
            fill = max(known)
            raw = [fill if x is None else x for x in raw]
            total = sum(raw)
            full = self.full_us(model, d)
            if full == float("inf") or total <= 0:
                continue
            k = full / total
            out[d] = [x * k for x in raw]
        self._scaled[model] = out
        return out

    def chunk_of(self, op_index, n_ops, n_chunks) -> int:
        if n_ops <= 0:
            return 0
        return min(n_chunks - 1, op_index * n_chunks // n_ops)

    def ops_in_chunk(self, chunk, n_ops, n_chunks) -> int:
        lo = (chunk * n_ops + n_chunks - 1) // n_chunks
        hi = ((chunk + 1) * n_ops + n_chunks - 1) // n_chunks
        return max(1, hi - lo)

    def chunk_cost(self, model, chunk, dev) -> float:
        sc = self.scaled(model)
        arr = sc.get(dev)
        if not arr:
            return float("inf")
        return arr[min(chunk, len(arr) - 1)]

    def predict(self, model, assignment) -> float:
        """assignment: 每个 chunk 的设备名列表 → 预测总延迟 us（含切换开销）。"""
        sc = self.scaled(model)
        total, prev = 0.0, None
        for i, dev in enumerate(assignment):
            arr = sc.get(dev)
            if not arr:
                return float("inf")
            total += arr[min(i, len(arr) - 1)]
            if prev is not None and prev != dev:
                total += self.transfer_us
            prev = dev
        return total

    # ---------- 单设备 vs 混合 ----------
    def report(self) -> dict:
        out = {}
        for m in self.models():
            single = {d: self.full_us(m, d) for d in DEVICES if self.full_us(m, d) != float("inf")}
            bd, bt = self.best_single(m)
            out[m] = {"single_us": single, "best": bd, "best_us": bt}
        return out
