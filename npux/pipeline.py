"""多流按设备分派的执行器（S5 架构工具）。

单流切分在小模型上常被固定开销吃掉；多流则让不同设备同时跑各自的流，
提升整机吞吐。历史上用 NPU+GPU 标定过 4 流吞吐，当前自研后端只保留 CPU/NPU，
仍可用本模块做同设备或多设备的多流并行。

每条流各自持有一份编译实例：Level Zero 命令队列不保证跨线程复用安全，
多花一份权重内存换确定性。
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
