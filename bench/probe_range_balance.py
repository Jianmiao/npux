"""探针：范围平衡能不能在只有 FP16 的 NPU 上拿回 BF16 级的动态范围。

构造一张故意溢出的图：恒等放大 40000 倍再缩回来。

    h = x · (40000·I)      # |h| ≈ 2e4 ~ 8e4，超过 f16 上限 65504
    y = h · (I/40000)      # 数学上 y == x

裸 f16 跑：h 溢出成 inf，y 跟着 inf。
过一遍 npuforge.ir.range：把 2^-2 折进 W1、把 2^2 折进 W2，
h 被压到 2e4 以内，全程不插任何算子。

第二组把 Sigmoid 插在 h 后面，验证模块能不能点出"非线性边界硬不可行"。
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

from npuforge import vcl, zero
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend
from npuforge.ir import range as R

N = 8
GAIN = 40000.0
F16_MAX = 65504.0


def build_proto(with_silu=False):
    x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, N])
    y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, N])
    W1 = np.eye(N, dtype=np.float32) * GAIN
    W2 = np.eye(N, dtype=np.float32) / GAIN
    nodes = [helper.make_node("MatMul", ["x", "W1"], ["h"])]
    if with_silu:
        nodes.append(helper.make_node("Sigmoid", ["h"], ["hs"]))
        nodes.append(helper.make_node("MatMul", ["hs", "W2"], ["y"]))
    else:
        nodes.append(helper.make_node("MatMul", ["h", "W2"], ["y"]))
    graph = helper.make_graph(nodes, "range_probe", [x], [y],
                              [numpy_helper.from_array(W1, "W1"),
                               numpy_helper.from_array(W2, "W2")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def run_npu(gr, feed):
    """把 IR 编成 blob 丢给 NPU 跑，返回 (输出, blob 字节数)。"""
    xml, wbin = export_ir(gr, weight_dtype="float16")
    ins = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(gr.inputs)]
    outs = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(gr.outputs)]
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    runtime = zero.Runtime().load(blob)
    name = runtime.inputs[0].name
    res = runtime.run({name: feed})
    return np.asarray(list(res.values())[0]), len(blob)


def emulate_f16(gr, feeds):
    """纯 numpy 的 f16 模拟器：每算完一个算子就把结果压回 f16。"""
    from npuforge.backends.cpu.executor import OPS

    vals = {k: np.asarray(a) for k, a in gr.weights.items()}
    vals.update({k: np.asarray(v) for k, v in feeds.items()})
    for node in gr.topo():
        fn = OPS.get(node.type)
        if fn is None:
            raise NotImplementedError(node.type)
        out = fn(node, vals)
        for k, a in out.items():
            out[k] = np.asarray(a).astype(np.float16)
        vals.update(out)
    return {t.name: vals[t.name] for t in gr.outputs}


def f32_reference(gr, feeds):
    from npuforge.backends.cpu.executor import run_graph
    return run_graph(gr, feeds)


def case(tag, with_silu=False):
    print(f"\n{'=' * 70}\n{tag}\n{'=' * 70}")
    rng = np.random.default_rng(7)
    x = rng.uniform(0.5, 2.0, (1, N)).astype(np.float32)

    gr = OnnxFrontend().load_proto(build_proto(with_silu), tag)
    xname = gr.inputs[0].name

    ref = f32_reference(gr, {xname: x})[gr.outputs[0].name]
    print(f"f32 参考: {np.array2string(ref.ravel(), precision=4, max_line_width=200)}")

    # ---- 裸跑 ----
    emu = emulate_f16(gr, {xname: x})[gr.outputs[0].name]
    print(f"f16 模拟 : {np.array2string(emu.astype(np.float32).ravel(), precision=4, max_line_width=200)}"
          f"   inf={int(np.sum(~np.isfinite(emu)))}/{emu.size}")
    try:
        got, nbytes = run_npu(gr, x.astype(np.float16))
        g32 = got.astype(np.float32)
        print(f"NPU 裸跑 : {np.array2string(g32.ravel(), precision=4, max_line_width=200)}"
              f"   inf={int(np.sum(~np.isfinite(g32)))}/{g32.size}   blob={nbytes} B")
    except Exception as e:                                     # noqa: BLE001
        print(f"NPU 裸跑失败: {type(e).__name__}: {str(e)[:300]}")

    # ---- 过范围平衡 ----
    ranges = R.calibrate(gr, {xname: x})
    rep = R.plan(gr, ranges)
    print("\n-- 规划 --")
    for k, v in sorted(ranges.items(), key=lambda kv: -kv[1])[:4]:
        print(f"   {k:<12} absmax={v:>10.4g}")
    balanced = R.rewrite(gr, rep)
    print(rep.summary())
    print(f"   算子数 {len(gr.ops)} -> {len(balanced.ops)}   权重改动={rep.folded}")

    emu2 = emulate_f16(balanced, {xname: x})[balanced.outputs[0].name]
    print(f"\nf16 模拟（适配后）: {np.array2string(emu2.astype(np.float32).ravel(), precision=4, max_line_width=200)}"
          f"   inf={int(np.sum(~np.isfinite(emu2)))}/{emu2.size}")
    try:
        got2, nbytes2 = run_npu(balanced, x.astype(np.float16))
        flat = got2.astype(np.float32).ravel()
        finite = np.isfinite(flat)
        r = ref.ravel()
        err = (float(np.max(np.abs(flat[finite] - r[finite])))
               / max(float(np.max(np.abs(r))), 1e-9)) if finite.any() else float("inf")
        print(f"NPU（适配后）    : {np.array2string(flat, precision=4, max_line_width=200)}"
              f"   inf={int(np.sum(~finite))}/{flat.size}   blob={nbytes2} B   相对误差={err:.3e}")
    except Exception as e:                                     # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"NPU 适配后失败: {type(e).__name__}: {str(e)[:300]}")


def case_saturation():
    """单层放大：看 NPU 溢出到底是变 inf 还是压平到 f16 上限。"""
    print(f"\n{'=' * 70}\nC 单层放大 4e4：溢出是 inf 还是饱和\n{'=' * 70}")
    x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, N])
    y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, N])
    W = np.eye(N, dtype=np.float32) * GAIN
    node = helper.make_node("MatMul", ["x", "W"], ["y"])
    g = helper.make_graph([node], "sat", [x], [y], [numpy_helper.from_array(W, "W")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    gr = OnnxFrontend().load_proto(m, "sat")

    xs = np.array([[1.8458, 1.6635, 1.9, 1.0, 0.5, 0.1, 1.6376, 0.9]], np.float32)
    out, _ = run_npu(gr, xs.astype(np.float16))
    o = np.asarray(out, np.float32).ravel()
    print(f"  输入     : {np.array2string(xs.ravel(), precision=2, max_line_width=200)}")
    print(f"  精确乘积 : {np.array2string(xs.ravel() * GAIN, precision=1, max_line_width=200)}")
    print(f"  NPU 输出 : {np.array2string(o, precision=1, max_line_width=200)}")
    clamped = np.sum(np.abs(o) >= F16_MAX)
    print(f"  触顶 {clamped}/{o.size} 处，全部塌到 {F16_MAX:g}")


def main():
    case("A 线性链：放大 4e4 再缩回")
    case("B 同一条链，Sigmoid 卡在溢出点后面", with_silu=True)
    case_saturation()


if __name__ == "__main__":
    sys.exit(main())
