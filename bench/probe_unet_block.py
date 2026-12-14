"""探针：SDXL 风格的 ResBlock 在 NPU 上能不能编译、扛不扛得住溢出。

结构照 SDXL 的 ResnetBlock2D 来（GroupNorm → SiLU → Conv 两遍，最后一层接近零初始化）：

    x ──GN──SiLU──Conv(W1)──GN──SiLU──Conv(W2)──(+)──y

W1 放大到让第一个 Conv 的输出冲到 1e5 量级，模拟 UNet 深层的激活爆量；
W2 保持很小（SDXL 原本就是零初始化最后一层），残差支路维持在自然尺度。

跑三档：
  1) gain=1，对 f32 参考 —— 验证 SiLU/GroupNorm/Conv/Add 这条链在 NPU 上正确
  2) gain 拉高，裸跑 —— 看溢出怎么坏
  3) gain 拉高 + 范围平衡 —— 看幂次缩放能不能救回来
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

from npuforge import vcl, zero
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend
from npuforge.ir import range as R

F32 = onnx.TensorProto.FLOAT
C, GROUPS, HW = 32, 8, 16
F16_MAX = 65504.0


def build(gain=1.0, seed=0):
    rng = np.random.default_rng(seed)
    x = helper.make_tensor_value_info("x", F32, [1, C, HW, HW])
    y = helper.make_tensor_value_info("y", F32, [1, C, HW, HW])

    k = 1.0 / np.sqrt(C * 9)
    w1 = (rng.standard_normal((C, C, 3, 3)) * k * gain).astype(np.float32)
    w2 = (rng.standard_normal((C, C, 3, 3)) * k * 0.05).astype(np.float32)
    g1 = np.ones(C, np.float32)
    g2 = np.ones(C, np.float32)
    b1 = np.zeros(C, np.float32)
    b2 = np.zeros(C, np.float32)

    inits = [numpy_helper.from_array(a, n) for a, n in
             ((w1, "W1"), (w2, "W2"), (g1, "g1"), (g2, "g2"), (b1, "b1"), (b2, "b2"))]
    nodes = [
        helper.make_node("GroupNormalization", ["x", "g1", "b1"], ["n1"],
                         num_groups=GROUPS, epsilon=1e-5),
        helper.make_node("Silu", ["n1"], ["s1"]),
        helper.make_node("Conv", ["s1", "W1"], ["c1"], pads=[1, 1, 1, 1], strides=[1, 1]),
        helper.make_node("GroupNormalization", ["c1", "g2", "b2"], ["n2"],
                         num_groups=GROUPS, epsilon=1e-5),
        helper.make_node("Silu", ["n2"], ["s2"]),
        helper.make_node("Conv", ["s2", "W2"], ["c2"], pads=[1, 1, 1, 1], strides=[1, 1]),
        helper.make_node("Add", ["c2", "x"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "resblock", [x], [y], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    return model


def run_npu(gr, feed):
    xml, wbin = export_ir(gr, weight_dtype="float16")
    ins = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(gr.inputs)]
    outs = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(gr.outputs)]
    blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    rt = zero.Runtime().load(blob)
    res = rt.run({rt.inputs[0].name: feed})
    return np.asarray(list(res.values())[0]), len(blob)


def stats(name, got, ref):
    g = np.asarray(got, np.float32).ravel()
    r = np.asarray(ref, np.float32).ravel()
    fin = np.isfinite(g)
    denom = max(float(np.max(np.abs(r))), 1e-9)
    err = float(np.max(np.abs(g[fin] - r[fin]))) / denom if fin.any() else float("inf")
    sat = int(np.sum(np.abs(g) >= F16_MAX * 0.999))
    print(f"  {name:<16} 相对误差={err:.3e}  非有限={int(np.sum(~fin))}  触顶={sat}  "
          f"均值={np.mean(np.abs(g[fin])) if fin.any() else float('nan'):.4g}")


def case(gain):
    print(f"\n{'=' * 70}\ngain={gain:g}  ResBlock\n{'=' * 70}")
    gr = OnnxFrontend().load_proto(build(gain), "resblock")
    xname = gr.inputs[0].name
    x = np.random.default_rng(1).standard_normal((1, C, HW, HW)).astype(np.float32)
    feeds = {xname: x}

    from npuforge.backends.cpu.executor import run_graph
    ref = run_graph(gr, feeds)[gr.outputs[0].name]

    ranges = R.calibrate(gr, feeds)
    top = sorted(ranges.items(), key=lambda kv: -kv[1])[:6]
    print("  校准 absmax 前五: " + ", ".join(f"{k}={v:.3g}" for k, v in top))

    try:
        got, n = run_npu(gr, x.astype(np.float16))
        stats("NPU 裸跑", got, ref)
        print(f"  blob={n} B  算子数={len(gr.ops)}")
    except Exception as e:                                    # noqa: BLE001
        print(f"  NPU 裸跑失败: {type(e).__name__}: {str(e)[:400]}")
        return

    rep = R.plan(gr, ranges)
    bal = R.rewrite(gr, rep)
    print("  " + rep.summary().replace("\n", "\n  "))
    try:
        got2, n2 = run_npu(bal, x.astype(np.float16))
        stats("NPU 适配后", got2, ref)
        print(f"  blob={n2} B  算子数={len(bal.ops)}（原 {len(gr.ops)}）")
    except Exception as e:                                    # noqa: BLE001
        print(f"  NPU 适配后失败: {type(e).__name__}: {str(e)[:400]}")


def main():
    case(1.0)
    case(30000.0)



if __name__ == "__main__":
    sys.exit(main())
