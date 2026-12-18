"""多流按设备分派的执行器（S5）。

单流切分在 5 个模型上都赚不到钱（见 bench/s5_scheduler.json）：把一张图切成几段，
每段都要单独编译、单独提交，算子融合全没了，跨设备只省下「这段在另一台设备更快」的
差值，抵不过固定开销。GPU 在这 5 个模型上几乎每个 chunk 都最快，所以最优切分退化成
「整图交给 GPU」。

三端协同真正能赢的是**多流**：GPU 和 NPU 是两块独立硬件，各自跑各自的流，互不抢执行
单元。实测 4 条流由「全 GPU」改成「GPU×2 + NPU×2」，resnet18 1.805×、
mobilenetv2 2.92×、bert-base 1.921×。

每条流各自持有一份编译实例：Level Zero 命令队列和 OV 的 CompiledModel 都不保证跨线程
复用一个实例是安全的，多花一份权重内存换确定性。
"""

import threading
import time


class StreamPool:
    """N 条推理流，每条绑定一台设备，并行执行。"""

    def __init__(self, graph, assignment, backends, shapes=None):
        """assignment: 设备名列表，长度即流数。backends: {name: Backend}。"""
        self.graph = graph
        self.assignment = list(assignment)
        self.streams = []
        for dev in self.assignment:
            be = backends.get(dev)
            if be is None:
                raise RuntimeError(f"没有后端 {dev}")
            self.streams.append((dev, be.compile(graph, shapes)))

    def __len__(self):
        return len(self.streams)

    def run(self, feeds_list):
        """feeds_list[i] 对应第 i 条流。返回每流输出。"""
        if len(feeds_list) != len(self.streams):
            raise ValueError(f"需要 {len(self.streams)} 份输入，给了 {len(feeds_list)}")
        out = [None] * len(self.streams)
        errs = []

        def worker(i, cg, fd):
            try:
                out[i] = cg.run(fd)
            except BaseException as e:  # 线程里的异常不能吞掉，否则调用方只看到 None
                errs.append(e)

        ths = [threading.Thread(target=worker, args=(i, cg, feeds_list[i]))
               for i, (_, cg) in enumerate(self.streams)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        if errs:
            raise errs[0]
        return out

    def throughput(self, feed, seconds=3.0):
        """所有流同时跑同一份输入，统计总吞吐。"""
        counts = [0] * len(self.streams)
        errs = []
        start = time.perf_counter()
        stop_at = start + seconds

        def worker(i, cg):
            n = 0
            try:
                while time.perf_counter() < stop_at:
                    cg.run(feed)
                    n += 1
            except BaseException as e:
                errs.append(e)
            counts[i] = n

        ths = [threading.Thread(target=worker, args=(i, cg))
               for i, (_, cg) in enumerate(self.streams)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        if errs:
            raise errs[0]
        dur = time.perf_counter() - start
        total = sum(counts)
        return {"infer": total, "sec": round(dur, 3), "ips": round(total / dur, 1),
                "per_stream": counts, "assignment": self.assignment}

    def close(self):
        for _, cg in self.streams:
            try:
                cg.close()
            except Exception:
                pass
