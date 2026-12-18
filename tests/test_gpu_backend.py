"""S4：GPU 后端的回归测试（无 GPU 时自动跳过）。"""

from types import SimpleNamespace

import numpy as np
import pytest

import npux as nf
from npux.backends.gpu import GpuBackend, gpu_query_table
from npux.ir import GraphBuilder

HAS_GPU = GpuBackend().available()
pytestmark = pytest.mark.skipif(not HAS_GPU, reason="GPU 后端不可用")


def _mm_graph():
    b = GraphBuilder("mm")
    b.add_input("x", (2, 8), "float32")
    w = np.random.default_rng(3).standard_normal((8, 4)).astype(np.float32)
    b.add_weight("W", w)
    b.add_weight("B", np.zeros(4, np.float32))
    b.add_op("MatMul", ["x", "W"], ["t"], name="mm")
    b.set_shape("t", (2, 4))
    b.add_op("Add", ["t", "B"], ["y"], name="add")
    b.set_shape("y", (2, 4))
    b.add_output("y", (2, 4), "float32")
    return b.build(), w


def test_gpu_available_and_named():
    g = GpuBackend()
    assert g.available()
    assert g.device_name()                      # "Intel(R) Arc(TM) Graphics (iGPU)"
    assert g.can_execute()


def test_supports_uses_self_kernel_table():
    g = GpuBackend()
    t = gpu_query_table()
    assert len(t) >= 20, "自研 GPU 能力表没加载"
    for op in ("MatMul", "Conv", "Softmax"):
        assert g.supports(SimpleNamespace(type=op, attrs={}))
    # 表里没有的算子必须判 False（不回落白名单）
    assert not g.supports(SimpleNamespace(type="NoSuchOp", attrs={}))


def test_compile_and_run_matches_numpy():
    graph, w = _mm_graph()
    cg = GpuBackend().compile(graph)
    try:
        x = np.random.default_rng(7).standard_normal((2, 8)).astype(np.float32)
        y = cg.run({cg.inputs[0]: x})[cg.outputs[0]]
        ref = x @ w
        assert y.shape == (2, 4)
        # 自研 OpenCL kernel 以 f32 执行，与 numpy 参考误差应很小
        assert np.max(np.abs(y - ref)) < 5e-3
        assert cg.meta["path"] == "self-kernel"
        assert cg.meta["ops"] == 2
    finally:
        cg.close()


def test_loader_device_gpu():
    """nf.load(device='gpu') 走单设备直连，不经过切分器。"""
    from npux.frontend.builders import bert as B

    sd = {}
    H, I, LAY, HEADS = 32, 64, 1, 2
    for n in ("q", "k", "v", "o"):
        sd[f"L0.attn.{n}.weight"] = np.eye(H, dtype=np.float32)
        sd[f"L0.attn.{n}.bias"] = np.zeros(H, np.float32)
    for ln in ("ln1", "ln2"):
        sd[f"L0.{ln}.weight"] = np.ones(H, np.float32)
        sd[f"L0.{ln}.bias"] = np.zeros(H, np.float32)
    sd["L0.ff1.weight"] = np.zeros((I, H), np.float32)
    sd["L0.ff1.bias"] = np.zeros(I, np.float32)
    sd["L0.ff2.weight"] = np.zeros((H, I), np.float32)
    sd["L0.ff2.bias"] = np.zeros(H, np.float32)
    cfg = {"model_type": "bert", "hidden_size": H, "num_hidden_layers": LAY,
           "num_attention_heads": HEADS, "intermediate_size": I, "layer_norm_eps": 1e-12}
    g = B.build(cfg, sd, batch=1, seq=16, mask_input=True)

    import tempfile, os
    from npux.formats import safetensors_fmt
    import json as _json

    d = tempfile.mkdtemp()
    p = os.path.join(d, "m.safetensors")
    safetensors_fmt.save(p, sd)
    open(os.path.join(d, "config.json"), "w").write(_json.dumps(cfg))
    m = nf.load(p, device="gpu", buckets=[16])
    try:
        y = m.run({"hidden": np.zeros((1, 16, H), np.float32)})
        assert list(y.values())[0].shape == (1, 16, H)
        assert m.stats["compiles"] == 1
    finally:
        m.close()
