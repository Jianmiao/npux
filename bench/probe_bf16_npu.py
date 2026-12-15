"""探针：NPU 到底吃不吃 BF16，还是偷偷降成 FP16。

做法：恒等矩阵当权重，输出就等于输入本身。再喂几个"能区分精度"的值：

    1 + 2^-9   bf16 抹成 1.0，f16/f32 保得住
    1 + 2^-10  bf16 抹成 1.0，f16 保得住
    1e5        f16 溢出成 inf，bf16 正常
    1e-30      f16 下溢成 0，bf16 正常

这样"范围"和"尾数"两件事一次看清。整张图按 bf16 建，不是只改权重。
"""
import numpy as np
import onnx
from onnx import helper

from npuforge import vcl, zero
from npuforge.frontend.ir_export import export_ir
from npuforge.frontend.onnx_frontend import OnnxFrontend

N = 8
VALUES = np.array([1.0 + 2 ** -9, 1.0 + 2 ** -10, 1e5, 1e-30,
                   3.1415927, 1.0, -1e5, 6.0e4], dtype=np.float32)
NAMES = ["1+2^-9", "1+2^-10", "1e5", "1e-30", "pi", "1.0", "-1e5", "6e4"]


def f32_to_bf16_bits(a):
    return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def bf16_bits_to_f32(b):
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_tensor(name, arr):
    flat = f32_to_bf16_bits(np.asarray(arr, np.float32).ravel())
    tp = onnx.TensorProto()
    tp.name = name
    tp.data_type = onnx.TensorProto.BFLOAT16
    tp.dims.extend(list(np.shape(arr)))
    tp.raw_data = flat.tobytes()
    return tp


def build_onnx(dtype_code):
    x = helper.make_tensor_value_info("x", dtype_code, [1, N])
    y = helper.make_tensor_value_info("y", dtype_code, [1, N])
    W = np.eye(N, dtype=np.float32)
    node = helper.make_node("MatMul", ["x", "W"], ["y"])
    init = bf16_tensor("W", W) if dtype_code == onnx.TensorProto.BFLOAT16 \
        else helper.make_tensor("W", dtype_code, [N, N], W.astype(
            np.float16 if dtype_code == onnx.TensorProto.FLOAT16 else np.float32).tobytes(), raw=True)
    g = helper.make_graph([node], "id", [x], [y], [init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m


def run_case(tag, dtype_code, wd, prec, feed_arr, decode):
    print(f"\n=== {tag} ===")
    m = build_onnx(dtype_code)
    try:
        gr = OnnxFrontend().load_proto(m, "id")
        xml, wbin = export_ir(gr, weight_dtype=wd)
        ins = [vcl.TensorSpec(i, prec, len(t.shape)) for i, t in enumerate(gr.inputs)]
        outs = [vcl.TensorSpec(i, prec, len(t.shape)) for i, t in enumerate(gr.outputs)]
        blob = vcl.Compiler().compile(xml, wbin, ins, outs)
    except Exception as e:
        print(f"  失败: {type(e).__name__}: {str(e)[:400]}")
        return
    print(f"  编译通过，blob {len(blob)} B（对照 f32 版 68120 B）")
    try:
        g = zero.Runtime().load(blob)
        name = g.inputs[0].name
        out = g.run({name: feed_arr})
        o = np.asarray(list(out.values())[0]).ravel()
        got = decode(o)
        print(f"  {'输入':<10}{'输出':<16}{'bf16 预期':<16}{'f16 预期':<16}")
        for nm, v, gv in zip(NAMES, VALUES, got):
            eb = bf16_bits_to_f32(f32_to_bf16_bits(np.float32(v))).item()
            ef = float(np.float16(v)) if abs(v) < 70000 else float("inf")
            print(f"  {nm:<10}{gv:<16.6g}{eb:<16.6g}{ef:<16.6g}")
    except Exception as e:
        print(f"  运行失败: {type(e).__name__}: {str(e)[:300]}")


def main():
    n = VALUES.reshape(1, N)
    # 1) 全图 BF16
    run_case("全图 BF16", onnx.TensorProto.BFLOAT16, "bfloat16", "bf16",
             f32_to_bf16_bits(n).view(np.float16),
             lambda o: bf16_bits_to_f32(o.view(np.uint16)))
    # 2) f16 对照
    run_case("全图 FP16", onnx.TensorProto.FLOAT16, "float16", "f16",
             n.astype(np.float16),
             lambda o: o.astype(np.float32))
    # 3) f32 对照
    run_case("全图 FP32", onnx.TensorProto.FLOAT, "float32", "f32",
             n.astype(np.float32),
             lambda o: o.astype(np.float32))


if __name__ == "__main__":
    main()