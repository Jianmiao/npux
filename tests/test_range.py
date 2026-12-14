"""范围平衡 pass：规划、折叠、非线性边界阻塞。

不依赖 NPU，也不依赖 openvino：用 numpy 的 f16 模拟器就能判定溢出与否。
"""
import numpy as np
import pytest

from npuforge.backends.cpu.executor import OPS
from npuforge.ir import GraphBuilder
from npuforge.ir import range as R

N = 8
GAIN = 40000.0


def _chain(nonlinear=None):
    """x -> MatMul(4e4) -> [非线性] -> MatMul(1/4e4) -> y"""
    b = GraphBuilder("chain")
    b.add_input("x", (1, N), "float32")
    b.add_weight("w1", (np.eye(N, dtype=np.float32) * GAIN))
    b.add_weight("w2", (np.eye(N, dtype=np.float32) / GAIN))
    b.set_shape("h", (1, N), "float32")
    b.add_op("MatMul", ["x", "w1"], ["h"], name="mm1")
    mid = "h"
    if nonlinear:
        b.set_shape("hs", (1, N), "float32")
        b.add_op(nonlinear, ["h"], ["hs"], name="nl")
        mid = "hs"
    b.add_op("MatMul", [mid, "w2"], ["y"], name="mm2")
    b.add_output("y", (1, N), "float32")
    return b.build()


def _emu_f16(graph, feeds):
    """每算完一个算子就把张量压回 f16，模拟真实的 f16 数据通路。"""
    vals = {k: np.asarray(v) for k, v in graph.weights.items()}
    vals.update({k: np.asarray(v) for k, v in feeds.items()})
    for node in graph.topo():
        out = OPS[node.type](node, vals)
        for k, a in out.items():
            out[k] = np.asarray(a).astype(np.float16)
        vals.update(out)
    return {t.name: vals[t.name] for t in graph.outputs}


def _feeds(graph):
    x = np.linspace(0.6, 1.9, N, dtype=np.float32).reshape(1, N)
    return {graph.inputs[0].name: x}


def test_overflow_is_real():
    """先证明靶子是真的：裸 f16 在这条链上确实炸。"""
    g = _chain()
    out = _emu_f16(g, _feeds(g))["y"]
    assert not np.all(np.isfinite(out.astype(np.float32)))


def test_plan_picks_power_of_two():
    g = _chain()
    rep = R.plan(g, R.calibrate(g, _feeds(g)))
    assert "h" in rep.scales
    for v in rep.scales.values():
        k = np.log2(v)
        assert abs(k - round(k)) < 1e-9, "尺度必须是 2 的整数次幂"
    assert rep.scales["h"] == 0.25          # 7.6e4 -> 1.9e4


def test_fold_into_weights_keeps_op_count():
    g = _chain()
    rep = R.plan(g, R.calibrate(g, _feeds(g)))
    g2 = R.rewrite(g, rep)
    assert len(g2.ops) == len(g.ops)         # 线性链不插算子
    assert rep.inserted == 0
    assert rep.folded == 2

    f32 = {k: np.asarray(v) for k, v in g.weights.items()}
    x = _feeds(g)["x"]
    ref = (x @ f32["w1"]) @ f32["w2"]
    got = _emu_f16(g2, {"x": x})["y"].astype(np.float32)
    assert np.all(np.isfinite(got))
    rel = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
    assert rel < 2e-3, f"相对误差 {rel:.3e} 超过 f16 量化步长"


def test_relu_is_scale_transparent():
    """Relu 满足 f(sx)=s·f(x)，不该被当成非线性边界钉死。"""
    g = _chain(nonlinear="Relu")
    rep = R.plan(g, R.calibrate(g, _feeds(g)))
    assert not rep.breaches
    g2 = R.rewrite(g, rep)
    got = _emu_f16(g2, _feeds(g))["y"].astype(np.float32)
    assert np.all(np.isfinite(got))


def test_sigmoid_boundary_reported():
    """Sigmoid 不满足尺度等价，必须被点名为硬阻塞，且不被改写。"""
    g = _chain(nonlinear="Sigmoid")
    rep = R.plan(g, R.calibrate(g, _feeds(g)))
    assert any(n == "h" for n, _, _ in rep.breaches)
    g2 = R.rewrite(g, rep)
    assert rep.folded == 0 and rep.inserted == 0
    assert len(g2.ops) == len(g.ops)
    assert np.allclose(np.asarray(g2.weights["w1"]), np.asarray(g.weights["w1"]))


def test_calibrate_records_every_tensor():
    g = _chain()
    ranges = R.calibrate(g, _feeds(g))
    assert set(ranges) >= {"x", "h", "y"}
    assert ranges["h"] == pytest.approx(7.6e4, rel=0.2)