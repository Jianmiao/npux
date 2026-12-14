"""CPU 后端卷积权重缓存：同进程换图不能串味。

之前缓存键是 (节点名, 形状)，同一进程里跑第二张图、节点名和形状相同但权重不同时，
会静默命中上一张图的权重。对拍、校准、基准全走这条 torch 快路径，撞一次就是错结果，
而且错得毫无声响——所以这里锁死。
"""
import numpy as np

from npuforge.backends.cpu.executor import run_graph
from npuforge.ir import GraphBuilder


def _conv_graph(weight_value, name="g"):
    b = GraphBuilder(name)
    b.add_input("x", (1, 4, 8, 8), "float32")
    w = np.full((4, 4, 3, 3), weight_value, np.float32)
    b.add_weight("w", w)
    b.set_shape("y", (1, 4, 8, 8), "float32")
    # 两张图用同一个节点名，正是当初撞键的形状
    b.add_op("Conv", ["x", "w"], ["y"], name="Conv_0", pads=[1, 1, 1, 1])
    b.add_output("y", (1, 4, 8, 8), "float32")
    return b.build()


def test_same_node_name_different_weights():
    x = np.ones((1, 4, 8, 8), np.float32)
    g1 = _conv_graph(1.0)
    g2 = _conv_graph(2.0)

    y1 = run_graph(g1, {"x": x})["y"]
    y2 = run_graph(g2, {"x": x})["y"]
    y1_again = run_graph(g1, {"x": x})["y"]     # 回头再跑第一张，不能拿到第二张的缓存

    # 3x3 全 1 权重、padding=1、输入全 1：中心像素 9 个 tap，角上 4 个
    assert np.isclose(y1[0, 0, 4, 4], 9.0 * 1.0 * 4)
    assert np.isclose(y2[0, 0, 4, 4], 9.0 * 2.0 * 4)
    assert np.allclose(y1, y1_again)