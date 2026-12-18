"""方案2最小探针：权重作为 graph input（动态权重 / 让 NPU 学会通用语言）。

流程：
  torch 导出权重为显式输入的 ONNX → compile_onnx_bytes 编译一次
  → 同一 Graph 连续喂不同权重运行，对比 torch 参考结果。

检查：Conv、MatMul；小尺寸+SDXL 级尺寸；以及同结构静态权重 blob 的耗时对比。
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from npux.diffusion import segments as S
from npux import zero


class ConvDyn(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, w):
        return F.conv2d(x, w, padding=1)


class LinearDyn(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, w):
        return F.linear(x, w)


class ResBlockDyn(nn.Module):
    """两连 Conv 残差块：一个 graph 同时带两份动态权重，更接近 SDXL 段。"""
    def __init__(self):
        super().__init__()

    def forward(self, x, w1, w2):
        h = F.conv2d(x, w1, padding=1)
        h = F.silu(h)
        return x + F.conv2d(h, w2, padding=1)


def _export(mod, inames, samples, out_names=("y",)):
    import io
    buf = io.BytesIO()
    torch.onnx.export(mod, tuple(samples), buf, input_names=list(inames),
                      output_names=list(out_names), opset_version=17,
                      do_constant_folding=True, dynamo=False)
    return buf.getvalue()


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _report(tag: str, got: np.ndarray, ref: np.ndarray):
    d = np.abs(got.astype(np.float32) - ref.astype(np.float32))
    cos = _cos(got, ref)
    print(f"  [{tag}] cos={cos:.8f} max_abs={float(d.max()):.6g} "
          f"mean_abs={float(d.mean()):.6g} ref_absmax={float(np.abs(ref).max()):.4g}")
    return cos, float(d.max())


def _check_onnx_dynamic(data: bytes, required_input: str):
    import onnx
    p = onnx.load_from_string(data)
    ins = [v.name for v in p.graph.input]
    inits = [t.name for t in p.graph.initializer]
    print(f"  onnx inputs={ins} initializers={inits}")
    assert required_input in ins and required_input not in inits, "权重没有成为 graph input"


def _compile_dyn(data: bytes, weight_dtype: str) -> bytes:
    """与 compile_onnx_bytes 同路径，但 TensorSpec 精度跟 IR 输入精度一致（f16/f32）。"""
    import onnx
    from npux.frontend import OnnxFrontend
    from npux.frontend.ir_export import export_ir
    from npux import vcl

    proto = onnx.load_from_string(data)
    g = OnnxFrontend().load_proto(proto, name="seg")
    xml, wbin = export_ir(g, weight_dtype=weight_dtype)
    prec = "f16" if weight_dtype == "float16" else "f32"
    ins = [vcl.TensorSpec(i, prec, len(t.shape)) for i, t in enumerate(g.inputs)]
    outs = [vcl.TensorSpec(i, prec, len(t.shape)) for i, t in enumerate(g.outputs)]
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    del g, proto, xml, wbin
    return blob


def run_case(name: str, mod, inames, samples, weight_name: str, weight_a: np.ndarray,
             weight_b: np.ndarray, feed_fn, ref_fn, iters: int = 10,
             weight_dtype: str = "float32"):
    print(f"\n=== {name} [{weight_dtype}] ===")
    t0 = time.perf_counter()
    data = _export(mod, inames, samples)
    print(f"  onnx {len(data)/1e6:.3f} MB, export {time.perf_counter()-t0:.2f}s")
    _check_onnx_dynamic(data, weight_name)

    t0 = time.perf_counter()
    blob = _compile_dyn(data, weight_dtype)
    print(f"  compiled blob {len(blob)/1e6:.3f} MB in {time.perf_counter()-t0:.2f}s")

    rt = zero.Runtime()
    t0 = time.perf_counter()
    g = rt.load(blob)
    print(f"  graph load+init {time.perf_counter()-t0:.2f}s, init_stage={g.init_stage}")
    for a in g.args:
        print(f"    arg[{a.index}] {a.name!r} input={a.is_input} shape={a.shape} "
              f"prec={a.precision} layout={a.layout} nbytes={a.nbytes}")
    assert weight_name in [a.name for a in g.inputs], "编译产物的 graph input 里没有权重"

    # 正确性：同图先后喂两份不同权重
    for tag, w in (("wA", weight_a), ("wB", weight_b)):
        feeds = feed_fn(w)
        out = g.run(feeds)[g.outputs[0].name]
        ref = ref_fn(w)
        _report(tag, out, ref)

    # 再次换回 wA，确认 graph 没有缓存上一份权重
    out = g.run(feed_fn(weight_a))[g.outputs[0].name]
    _report("wA-repeat", out, ref_fn(weight_a))

    # 计时：W 交替，全部走同一 Graph
    g.run(feed_fn(weight_a))  # warm
    times = []
    for i in range(iters):
        w = weight_a if i % 2 == 0 else weight_b
        t0 = time.perf_counter()
        g.run(feed_fn(w))
        times.append(time.perf_counter() - t0)
    print(f"  dynamic run: mean={np.mean(times)*1000:.2f}ms "
          f"min={np.min(times)*1000:.2f}ms max={np.max(times)*1000:.2f}ms")
    g.close()
    return len(blob), times


def main():
    print(f"python={sys.version.split()[0]} torch={torch.__version__}")
    rng = np.random.default_rng(0)

    # ---------- 1) 小 Conv ----------
    x1 = rng.standard_normal((1, 8, 16, 16), dtype=np.float32)
    w1a_t = torch.from_numpy(rng.standard_normal((8, 8, 3, 3)).astype(np.float32))
    w1b_t = torch.from_numpy(rng.standard_normal((8, 8, 3, 3)).astype(np.float32))
    w1a, w1b = w1a_t.numpy(), w1b_t.numpy()
    with torch.no_grad():
        ref1a = F.conv2d(torch.from_numpy(x1), w1a_t, padding=1).numpy()
        ref1b = F.conv2d(torch.from_numpy(x1), w1b_t, padding=1).numpy()
    run_case("Conv 8ch 3x3 16x16",
             ConvDyn(), ["x", "w"], [torch.from_numpy(x1), w1a_t],
             "w",
             w1a, w1b,
             lambda w: {"x": x1, "w": w},
             lambda w: F.conv2d(torch.from_numpy(x1), torch.from_numpy(w), padding=1).numpy(),
             iters=20)

    # ---------- 2) 小 Linear ----------
    x2 = rng.standard_normal((1, 32), dtype=np.float32)
    w2a_t = torch.from_numpy(rng.standard_normal((64, 32)).astype(np.float32))
    w2b_t = torch.from_numpy(rng.standard_normal((64, 32)).astype(np.float32))
    w2a, w2b = w2a_t.numpy(), w2b_t.numpy()
    run_case("Linear 32->64",
             LinearDyn(), ["x", "w"], [torch.from_numpy(x2), w2a_t],
             "w",
             w2a, w2b,
             lambda w: {"x": x2, "w": w},
             lambda w: F.linear(torch.from_numpy(x2), torch.from_numpy(w)).numpy(),
             iters=20)

    # ---------- 3) SDXL 级大权重 ----------
    # 3a) Conv 320->320 3x3, 空间 34x60（latent 136x240 的 in5/in6 附近分辨率）
    x3 = rng.standard_normal((1, 320, 34, 60)).astype(np.float32)
    w3a_t = torch.from_numpy((rng.standard_normal((320, 320, 3, 3)) * 0.02).astype(np.float32))
    w3b_t = torch.from_numpy((rng.standard_normal((320, 320, 3, 3)) * 0.02).astype(np.float32))
    w3a, w3b = w3a_t.numpy(), w3b_t.numpy()
    print(f"\n[big conv params] {w3a.size} elems = {w3a.nbytes/1e6:.2f} MB f32")
    run_case("Conv SDXL 320ch 3x3 34x60",
             ConvDyn(), ["x", "w"], [torch.from_numpy(x3), w3a_t],
             "w", w3a, w3b,
             lambda w: {"x": x3, "w": w},
             lambda w: F.conv2d(torch.from_numpy(x3), torch.from_numpy(w), padding=1).numpy(),
             iters=5)

    # 3b) Linear 1024->1280, 1 token
    x4 = rng.standard_normal((1, 1024), dtype=np.float32)
    w4a_t = torch.from_numpy((rng.standard_normal((1280, 1024)) * 0.02).astype(np.float32))
    w4b_t = torch.from_numpy((rng.standard_normal((1280, 1024)) * 0.02).astype(np.float32))
    w4a, w4b = w4a_t.numpy(), w4b_t.numpy()
    print(f"\n[big linear params] {w4a.size} elems = {w4a.nbytes/1e6:.2f} MB f32")
    run_case("Linear SDXL 1024->1280",
             LinearDyn(), ["x", "w"], [torch.from_numpy(x4), w4a_t],
             "w", w4a, w4b,
             lambda w: {"x": x4, "w": w},
             lambda w: F.linear(torch.from_numpy(x4), torch.from_numpy(w)).numpy(),
             iters=5)

    # ---------- 4) f16 权重输入（贴近原始 f16 checkpoint，不等成 f32）----------
    x3h = x3.astype(np.float16)
    w3ah, w3bh = w3a.astype(np.float16), w3b.astype(np.float16)
    run_case("Conv SDXL 320ch 3x3 34x60",
             ConvDyn(), ["x", "w"], [torch.from_numpy(x3h), torch.from_numpy(w3ah)],
             "w", w3ah, w3bh,
             lambda w: {"x": x3h, "w": w},
             lambda w: F.conv2d(torch.from_numpy(x3h).float(),
                                torch.from_numpy(w).float(), padding=1).numpy(),
             iters=5, weight_dtype="float16")

    x4h = x4.astype(np.float16)
    w4ah, w4bh = w4a.astype(np.float16), w4b.astype(np.float16)
    run_case("Linear SDXL 1024->1280",
             LinearDyn(), ["x", "w"], [torch.from_numpy(x4h), torch.from_numpy(w4ah)],
             "w", w4ah, w4bh,
             lambda w: {"x": x4h, "w": w},
             lambda w: F.linear(torch.from_numpy(x4h).float(),
                                torch.from_numpy(w).float()).numpy(),
             iters=5, weight_dtype="float16")

    # ---------- 5) 残差块多权重（同一 graph 两个权重输入）----------
    print("\n=== ResBlock 320ch 3x3 8x8 + 2 weights [float16] ===")
    x5 = rng.standard_normal((1, 320, 8, 8)).astype(np.float16)
    w5a1 = (rng.standard_normal((320, 320, 3, 3)) * 0.02).astype(np.float16)
    w5a2 = (rng.standard_normal((320, 320, 3, 3)) * 0.02).astype(np.float16)
    w5b1 = (rng.standard_normal((320, 320, 3, 3)) * 0.02).astype(np.float16)
    w5b2 = (rng.standard_normal((320, 320, 3, 3)) * 0.02).astype(np.float16)
    data5 = _export(ResBlockDyn(), ["x", "w1", "w2"],
                    [torch.from_numpy(x5), torch.from_numpy(w5a1), torch.from_numpy(w5a2)],
                    out_names=("y",))
    _check_onnx_dynamic(data5, "w1")
    _check_onnx_dynamic(data5, "w2")
    t0 = time.perf_counter()
    blob5 = _compile_dyn(data5, "float16")
    print(f"  compiled blob {len(blob5)/1e6:.3f} MB in {time.perf_counter()-t0:.2f}s")
    rt = zero.Runtime()
    g5 = rt.load(blob5)
    for a in g5.args:
        print(f"    arg[{a.index}] {a.name!r} input={a.is_input} shape={a.shape} prec={a.precision}")
    assert {"w1", "w2"} <= {a.name for a in g5.inputs}

    def ref5(x, w1, w2):
        with torch.no_grad():
            xt = torch.from_numpy(x).float()
            h = F.conv2d(xt, torch.from_numpy(w1).float(), padding=1)
            h = F.silu(h)
            return (xt + F.conv2d(h, torch.from_numpy(w2).float(), padding=1)).numpy()

    for tag, (w1, w2) in (("A", (w5a1, w5a2)), ("B", (w5b1, w5b2)), ("A-repeat", (w5a1, w5a2))):
        out = g5.run({"x": x5, "w1": w1, "w2": w2})[g5.outputs[0].name]
        _report(tag, out, ref5(x5, w1, w2))
    g5.run({"x": x5, "w1": w5a1, "w2": w5a2})
    ts = []
    for i in range(10):
        w1, w2 = (w5a1, w5a2) if i % 2 == 0 else (w5b1, w5b2)
        t0 = time.perf_counter()
        g5.run({"x": x5, "w1": w1, "w2": w2})
        ts.append(time.perf_counter() - t0)
    print(f"  dynamic run: mean={np.mean(ts)*1000:.2f}ms min={np.min(ts)*1000:.2f}ms max={np.max(ts)*1000:.2f}ms")
    g5.close()

    print("\nDONE")


if __name__ == "__main__":
    main()