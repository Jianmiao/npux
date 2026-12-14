"""StreamPool：多流按设备并行。"""
import numpy as np
import pytest

pytest.importorskip("openvino")

from npuforge.backends.cpu import CpuBackend
from npuforge.backends.gpu import GpuBackend
from npuforge.ir import Graph, GraphBuilder
from npuforge.pipeline import StreamPool


def _tiny():
    b = GraphBuilder("tiny")
    b.add_input("x", (1, 4), "float32")
    b.add_weight("w", np.ones((4, 4), np.float32))
    b.add_op("MatMul", ["x", "w"], ["y"], "float32")
    b.add_output("y", (1, 4), "float32")
    return b.build()


def test_pool_runs_all_streams():
    g = _tiny()
    be = {"cpu": CpuBackend()}
    pool = StreamPool(g, ["cpu", "cpu"], be)
    try:
        feeds = [{"x": np.ones((1, 4), np.float32)}, {"x": np.full((1, 4), 2.0, np.float32)}]
        out = pool.run(feeds)
        assert len(out) == 2
        assert np.allclose(out[0]["y"], 4.0)
        assert np.allclose(out[1]["y"], 8.0)
    finally:
        pool.close()


def test_pool_rejects_unknown_device():
    g = _tiny()
    with pytest.raises(RuntimeError):
        StreamPool(g, ["nope"], {})


def test_pool_throughput_positive():
    g = _tiny()
    pool = StreamPool(g, ["cpu"], {"cpu": CpuBackend()})
    try:
        r = pool.throughput({"x": np.ones((1, 4), np.float32)}, seconds=0.3)
        assert r["infer"] > 0
        assert r["ips"] > 0
    finally:
        pool.close()
