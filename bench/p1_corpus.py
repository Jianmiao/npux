"""P1：真实世界算子语料库 —— 类型覆盖率的真实分母。

五个模型全是「已适配 NPU」的样本，在它们身上算覆盖率必然接近 100%，没有信息量。
这个脚本换个方向：把 CV / NLP / 音频推理里真正会遇到的 ONNX 算子逐个造成最小模型，
先用 onnx.reference 参考实现验证模型本身合法，再走我们的三分类：

  supported        前端能导 + NPU 原生支持（并真跑一次对拍 cos）
  frontend_blocked 前端导出器不认识（我们的债）
  npu_unsupported  前端能导但 NPU 编译器不接（硬限制）
  dynamic_blocked  需要动态 shape（策略性拒绝，不计入能力缺失）
  invalid          模型本身不合法（脚本的错，不计入分母）

输出 bench/p1_corpus.json
"""
from __future__ import annotations

import json
import os
import sys
import traceback

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, ".")
OUT_DIR = "bench/corpus_models"
OUT_JSON = "bench/p1_corpus.json"
os.makedirs(OUT_DIR, exist_ok=True)

F = TensorProto.FLOAT
I64 = TensorProto.INT64
I32 = TensorProto.INT32
B = TensorProto.BOOL


def _vi(n, s, dt=F):
    return helper.make_tensor_value_info(n, dt, s)


def _ini(n, a):
    return numpy_helper.from_array(np.asarray(a), n)


def _save(name, nodes, inputs, outputs, inits=(), opset=13):
    g = helper.make_graph(list(nodes), name, list(inputs), list(outputs), list(inits))
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    p = os.path.join(OUT_DIR, f"{name}.onnx")
    onnx.save(m, p)
    return p


def build():
    """返回 {op: (path, feeds)}。feeds 用于参考实现与 NPU 对拍。"""
    c = {}

    def add(op, nodes, inputs, outputs, inits=(), feeds=None, opset=13):
        c[op] = (_save(op.lower(), nodes, inputs, outputs, inits, opset), feeds or {})

    rng = np.random.default_rng(7)

    # ---------------- 卷积族 ----------------
    x4 = _vi("x", [1, 4, 16, 16])
    add("ConvTranspose",
        [helper.make_node("ConvTranspose", ["x", "w"], ["o"], strides=[2, 2])],
        [x4], [_vi("o", [1, 8, 32, 32])],
        [_ini("w", rng.random((4, 8, 3, 3), dtype=np.float32))],
        {"x": rng.random((1, 4, 16, 16), dtype=np.float32)})
    add("BatchNormalization",
        [helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["o"])],
        [x4], [_vi("o", [1, 4, 16, 16])],
        [_ini("s", np.ones(4, np.float32)), _ini("b", np.zeros(4, np.float32)),
         _ini("m", np.zeros(4, np.float32)), _ini("v", np.ones(4, np.float32))],
        {"x": rng.random((1, 4, 16, 16), dtype=np.float32)})
    add("InstanceNormalization",
        [helper.make_node("InstanceNormalization", ["x", "s", "b"], ["o"])],
        [x4], [_vi("o", [1, 4, 16, 16])],
        [_ini("s", np.ones(4, np.float32)), _ini("b", np.zeros(4, np.float32))],
        {"x": rng.random((1, 4, 16, 16), dtype=np.float32)})
    add("GroupNormalization",
        [helper.make_node("GroupNormalization", ["x", "s", "b"], ["o"], num_groups=2)],
        [x4], [_vi("o", [1, 4, 16, 16])],
        [_ini("s", np.ones(4, np.float32)), _ini("b", np.zeros(4, np.float32))],
        {"x": rng.random((1, 4, 16, 16), dtype=np.float32)}, opset=21)
    add("AveragePool",
        [helper.make_node("AveragePool", ["x"], ["o"], kernel_shape=[2, 2], strides=[2, 2])],
        [x4], [_vi("o", [1, 4, 8, 8])], (), {"x": rng.random((1, 4, 16, 16), dtype=np.float32)})
    add("GlobalMaxPool",
        [helper.make_node("GlobalMaxPool", ["x"], ["o"])],
        [x4], [_vi("o", [1, 4, 1, 1])], (), {"x": rng.random((1, 4, 16, 16), dtype=np.float32)})
    add("LRN",
        [helper.make_node("LRN", ["x"], ["o"], size=3)],
        [x4], [_vi("o", [1, 4, 16, 16])], (),
        {"x": rng.random((1, 4, 16, 16), dtype=np.float32) + 0.1})
    add("DepthToSpace",
        [helper.make_node("DepthToSpace", ["x"], ["o"], blocksize=2)],
        [x4], [_vi("o", [1, 1, 32, 32])], (), {"x": rng.random((1, 4, 16, 16), dtype=np.float32)})
    add("SpaceToDepth",
        [helper.make_node("SpaceToDepth", ["x"], ["o"], blocksize=2)],
        [x4], [_vi("o", [1, 16, 8, 8])], (), {"x": rng.random((1, 4, 16, 16), dtype=np.float32)})

    # ---------------- 逐元素激活族 ----------------
    x = _vi("x", [1, 4, 8, 8])
    # 取值要跨越整数边界，否则 Floor/Ceil/Round 的参考值恒为 0，cos 没有信息量
    xv = (rng.random((1, 4, 8, 8)) * 10 - 5).astype(np.float32)
    for op, kw, ops in [("LeakyRelu", {"alpha": 0.01}, 13), ("Elu", {"alpha": 1.0}, 13),
                        ("Selu", {}, 13), ("HardSigmoid", {"alpha": 0.2, "beta": 0.5}, 13),
                        ("HardSwish", {}, 14), ("Softplus", {}, 13), ("Softsign", {}, 13),
                        ("Sign", {}, 13), ("Floor", {}, 13), ("Ceil", {}, 13), ("Round", {}, 11),
                        ("Relu", {}, 13), ("Sigmoid", {}, 13), ("Tanh", {}, 13), ("Erf", {}, 13)]:
        add(op, [helper.make_node(op, ["x"], ["o"], **kw)], [x], [_vi("o", [1, 4, 8, 8])], (),
            {"x": xv}, opset=ops)
    add("PRelu", [helper.make_node("PRelu", ["x", "s"], ["o"])], [x], [_vi("o", [1, 4, 8, 8])],
        [_ini("s", np.full(4, 0.25, np.float32))], {"x": xv})
    add("Reciprocal", [helper.make_node("Reciprocal", ["x"], ["o"])], [x], [_vi("o", [1, 4, 8, 8])],
        (), {"x": xv + 0.1})

    # ---------------- 归约 / 索引 ----------------
    add("ReduceMean", [helper.make_node("ReduceMean", ["x"], ["o"], axes=[1], keepdims=1)],
        [x], [_vi("o", [1, 1, 8, 8])], (), {"x": xv})
    add("ReduceMax", [helper.make_node("ReduceMax", ["x"], ["o"], axes=[1], keepdims=1)],
        [x], [_vi("o", [1, 1, 8, 8])], (), {"x": xv})
    add("ReduceProd", [helper.make_node("ReduceProd", ["x"], ["o"], axes=[1], keepdims=1)],
        [x], [_vi("o", [1, 1, 8, 8])], (), {"x": xv})
    add("ArgMax", [helper.make_node("ArgMax", ["x"], ["o"], axis=1, keepdims=0)],
        [x], [_vi("o", [1, 8, 8], I64)], (), {"x": xv})
    add("ArgMin", [helper.make_node("ArgMin", ["x"], ["o"], axis=1, keepdims=0)],
        [x], [_vi("o", [1, 8, 8], I64)], (), {"x": xv})
    add("Split", [helper.make_node("Split", ["x"], ["o1", "o2", "o3", "o4"], axis=1)],
        [x], [_vi("o1", [1, 1, 8, 8]), _vi("o2", [1, 1, 8, 8]),
         _vi("o3", [1, 1, 8, 8]), _vi("o4", [1, 1, 8, 8])], (), {"x": xv})
    add("Expand", [helper.make_node("Expand", ["x", "shp"], ["o"])],
        [_vi("x", [1, 4, 1, 1])], [_vi("o", [1, 4, 8, 8])],
        [_ini("shp", np.array([1, 4, 8, 8], np.int64))],
        {"x": rng.random((1, 4, 1, 1), dtype=np.float32)})
    add("Tile", [helper.make_node("Tile", ["x", "rp"], ["o"])],
        [_vi("x", [1, 4, 4, 4])], [_vi("o", [1, 4, 8, 8])],
        [_ini("rp", np.array([1, 1, 2, 2], np.int64))],
        {"x": rng.random((1, 4, 4, 4), dtype=np.float32)})
    add("Pad", [helper.make_node("Pad", ["x", "pads", "cv"], ["o"], mode="constant")],
        [x], [_vi("o", [1, 4, 10, 10])],
        [_ini("pads", np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64)),
         _ini("cv", np.array(0.0, np.float32))], {"x": xv})
    add("GatherElements",
        [helper.make_node("GatherElements", ["x", "idx"], ["o"], axis=2)],
        [x], [_vi("o", [1, 4, 8, 8])],
        [_ini("idx", rng.integers(0, 8, (1, 4, 8, 8)).astype(np.int64))], {"x": xv})
    add("ScatterND", [helper.make_node("ScatterND", ["x", "idx", "upd"], ["o"])],
        [_vi("x", [4, 8])], [ _vi("o", [4, 8])],
        [_ini("idx", np.array([[1], [3]], np.int64)),
         _ini("upd", rng.random((2, 8), dtype=np.float32))],
        {"x": rng.random((4, 8), dtype=np.float32)})
    add("NonZero", [helper.make_node("NonZero", ["x"], ["o"])],
        [_vi("x", [1, 4, 4, 4])], [_vi("o", [4, 5], I64)],
        (), {"x": (rng.random((1, 4, 4, 4)) > 0.7).astype(np.float32)})
    add("CumSum", [helper.make_node("CumSum", ["x", "ax"], ["o"])],
        [_vi("x", [4, 8])], [_vi("o", [4, 8])],
        [_ini("ax", np.array(1, np.int64))], {"x": rng.random((4, 8), dtype=np.float32)})
    add("Range", [helper.make_node("Range", ["st", "lim", "dl"], ["o"])],
        [], [_vi("o", [8], F)],
        [_ini("st", np.array(0.0, np.float32)), _ini("lim", np.array(8.0, np.float32)),
         _ini("dl", np.array(1.0, np.float32))])
    add("ConstantOfShape", [helper.make_node("ConstantOfShape", ["shp"], ["o"])],
        [], [_vi("o", [1, 4, 8, 8])],
        [_ini("shp", np.array([1, 4, 8, 8], np.int64))])
    add("Size", [helper.make_node("Size", ["x"], ["o"])],
        [_vi("x", [1, 4, 8, 8])], [_vi("o", [], I64)], (), {"x": xv})
    add("Trilu", [helper.make_node("Trilu", ["x"], ["o"], upper=1)],
        [_vi("x", [8, 8])], [_vi("o", [8, 8])], (),
        {"x": rng.random((8, 8), dtype=np.float32)}, opset=14)

    # ---------------- 比较 / 选择 ----------------
    add("Where", [helper.make_node("Where", ["c", "a", "b"], ["o"])],
        [_vi("a", [1, 4, 8, 8]), _vi("b", [1, 4, 8, 8])], [_vi("o", [1, 4, 8, 8])],
        [_ini("c", (rng.random((1, 4, 8, 8)) > 0.5).astype(bool))],
        {"a": xv, "b": rng.random((1, 4, 8, 8), dtype=np.float32)})
    yv = xv.copy()
    # 一半相等、四分之一偏大、四分之一偏小 —— 让 Equal/Greater/Less 都有真值
    yv[:, :, 2:4, :] += 1.5
    yv[:, :, 4:6, :] -= 1.5
    for op in ("Equal", "Greater", "Less"):
        add(op, [helper.make_node(op, ["x", "y"], ["o"])],
            [_vi("x", [1, 4, 8, 8]), _vi("y", [1, 4, 8, 8])], [_vi("o", [1, 4, 8, 8], B)],
            (), {"x": xv, "y": yv})

    # ---------------- 归一化 / softmax 变体 ----------------
    add("LogSoftmax", [helper.make_node("LogSoftmax", ["x"], ["o"], axis=-1)],
        [x], [_vi("o", [1, 4, 8, 8])], (), {"x": xv})
    add("Softmax", [helper.make_node("Softmax", ["x"], ["o"], axis=-1)],
        [x], [_vi("o", [1, 4, 8, 8])], (), {"x": xv})

    # ---------------- 空间采样 / 检测 ----------------
    add("Resize", [helper.make_node("Resize", ["x", "roi", "sc"], ["o"], mode="nearest")],
        [_vi("x", [1, 4, 8, 8])], [_vi("o", [1, 4, 16, 16])],
        [_ini("roi", np.zeros(0, np.float32)), _ini("sc", np.array([1, 1, 2, 2], np.float32))],
        {"x": xv})
    add("GridSample", [helper.make_node("GridSample", ["x", "grid"], ["o"], mode="linear")],
        [_vi("x", [1, 4, 8, 8])], [_vi("o", [1, 4, 4, 4])],
        [_ini("grid", (rng.random((1, 4, 4, 2)) * 2 - 1).astype(np.float32))], {"x": xv}, opset=16)
    add("RoiAlign", [helper.make_node("RoiAlign", ["x", "rois", "bi"], ["o"],
                                     output_height=2, output_width=2, sampling_ratio=2)],
        [_vi("x", [1, 4, 16, 16]), _vi("rois", [3, 4])], [_vi("o", [3, 4, 2, 2])],
        [_ini("bi", np.array([0, 0, 0], np.int64))],
        {"x": rng.random((1, 4, 16, 16), dtype=np.float32),
         "rois": np.array([[2, 2, 12, 12], [4, 4, 9, 9], [1, 8, 14, 15]], np.float32)})
    add("NonMaxSuppression", [helper.make_node("NonMaxSuppression", ["b", "s", "mo"], ["o"])],
        [_vi("b", [1, 10, 4]), _vi("s", [1, 1, 10])], [_vi("o", [3, 3], I64)],
        [_ini("mo", np.array(3, np.int64))],
        {"b": rng.random((1, 10, 4), dtype=np.float32),
         "s": rng.random((1, 1, 10), dtype=np.float32)})

    # ---------------- 量化 ----------------
    add("QuantizeLinear", [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["o"])],
        [_vi("x", [1, 4, 8, 8])], [_vi("o", [1, 4, 8, 8], TensorProto.UINT8)],
        [_ini("s", np.array(0.02, np.float32)), _ini("z", np.array(128, np.uint8))],
        {"x": xv})
    add("DequantizeLinear",
        [helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["o"])],
        [], [_vi("o", [1, 4, 8, 8])],
        [_ini("xq", rng.integers(0, 255, (1, 4, 8, 8)).astype(np.uint8)),
         _ini("s", np.array(0.02, np.float32)), _ini("z", np.array(128, np.uint8))])

    # ---------------- 循环 ----------------
    # LSTM：单步、单层、单向。隐藏维 8，输入 4。
    W = _ini("W", rng.random((1, 32, 4), dtype=np.float32) * 0.1)
    R = _ini("R", rng.random((1, 32, 8), dtype=np.float32) * 0.1)
    Bb = _ini("Bb", np.zeros((1, 64), np.float32))
    add("LSTM", [helper.make_node("LSTM", ["x", "W", "R", "Bb"], ["Y", "Yh", "Yc"],
                                 hidden_size=8)],
        [_vi("x", [1, 3, 4])],
        [_vi("Y", [1, 1, 3, 8]), _vi("Yh", [1, 1, 8]), _vi("Yc", [1, 1, 8])],
        [W, R, Bb], {"x": rng.random((1, 3, 4), dtype=np.float32)})
    add("GRU", [helper.make_node("GRU", ["x", "W2", "R2", "B2"], ["Y", "Yh"],
                                hidden_size=8)],
        [_vi("x", [1, 3, 4])],
        [_vi("Y", [1, 1, 3, 8]), _vi("Yh", [1, 1, 8])],
        [_ini("W2", rng.random((1, 24, 4), dtype=np.float32) * 0.1),
         _ini("R2", rng.random((1, 24, 8), dtype=np.float32) * 0.1),
         _ini("B2", np.zeros((1, 48), np.float32))],
        {"x": rng.random((1, 3, 4), dtype=np.float32)})

    # ---------------- 其它常用 ----------------
    add("TopK", [helper.make_node("TopK", ["x", "k"], ["v", "i"], axis=1)],
        [x], [_vi("v", [1, 2, 8, 8]), _vi("i", [1, 2, 8, 8], I64)],
        [_ini("k", np.array([2], np.int64))], {"x": xv})
    add("Einsum", [helper.make_node("Einsum", ["x", "y"], ["o"], equation="abcd,abcd->abcd")],
        [x], [ _vi("o", [1, 4, 8, 8])],
        [_ini("y", rng.random((1, 4, 8, 8), dtype=np.float32))], {"x": xv})
    add("Cast", [helper.make_node("Cast", ["x"], ["o"], to=I64)],
        [x], [_vi("o", [1, 4, 8, 8], I64)],
        (), {"x": (rng.integers(0, 64, (1, 4, 8, 8)).astype(np.float32))})
    add("Flatten", [helper.make_node("Flatten", ["x"], ["o"], axis=1)],
        [x], [_vi("o", [1, 256])], (), {"x": xv})
    add("Identity", [helper.make_node("Identity", ["x"], ["o"])],
        [x], [_vi("o", [1, 4, 8, 8])], (), {"x": xv})

    return c


def main():
    from npuforge.coverage import report

    cases = build()
    rows = {}
    for op, (path, feeds) in cases.items():
        rec = {"model": path, "class": None}
        # 1) 模型本身合法性 + 数值参考
        ref = None
        m = onnx.load(path)
        try:
            onnx.checker.check_model(m)
        except Exception as e:
            rec["class"] = "invalid"
            rec["error"] = f"{type(e).__name__}: {e}"
            rows[op] = rec
            print(f"{op:22s} invalid            {rec['error'][:60]}")
            continue
        # 模型合法，参考实现跑不通（算子新、参考实现不全）不影响分类，只是没有数值真值
        try:
            from onnx.reference import ReferenceEvaluator

            if feeds:
                seed = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in feeds.items()}
                out = ReferenceEvaluator(m).run(None, seed)
                ref = out[0] if isinstance(out, list) else out
                rec["ref_shape"] = list(np.asarray(ref).shape)
            else:
                rec["ref_shape"] = "const-only"
        except Exception as e:
            rec["ref_error"] = f"{type(e).__name__}: {str(e)[:60]}"
            # 这几个算子太简单，参考实现缺了就直接用 numpy 算真值（不算"无法验证"）
            try:
                from onnx import numpy_helper as _nh
                ini = {t.name: _nh.to_array(t) for t in m.graph.initializer}
                if op == "Size":
                    x0 = next(iter(feeds.values())) if feeds else None
                    n = int(np.prod(x0.shape)) if x0 is not None else 1
                    ref = np.asarray(n, dtype=np.int64)
                elif op == "ConstantOfShape":
                    shape = [int(v) for v in ini["shp"].ravel().tolist()]
                    val = 0.0
                    if m.graph.node[0].attribute:
                        val = float(_nh.to_array(m.graph.node[0].attribute[0].t).ravel()[0])
                    ref = np.full(shape, val, dtype=np.float32)
                elif op == "Range":
                    vals = [float(ini[k].ravel()[0]) for k in ("start", "limit", "delta") if k in ini]
                    if len(vals) == 3:
                        ref = np.arange(vals[0], vals[1], vals[2], dtype=np.float32)
                elif op == "DequantizeLinear":
                    xq = next(iter(feeds.values()))
                    sc = float(ini["sc"].ravel()[0]) if "sc" in ini else 1.0
                    zp = float(ini["zp"].ravel()[0]) if "zp" in ini else 0.0
                    ref = (xq.astype(np.float32) - zp) * sc
                if ref is not None:
                    rec["ref_shape"] = list(np.asarray(ref).shape)
                    rec["ref_manual"] = True
            except Exception:
                pass

        # 1b) 参考实现跑不动 / 全常量模型：这几个算子直接 numpy 算真值
        if ref is None:
            try:
                from onnx import numpy_helper as _nh
                ini = {t.name: _nh.to_array(t) for t in m.graph.initializer}
                node = m.graph.node[0]
                iv = [ini.get(n) for n in node.input]
                if op == "Range" and len(iv) >= 3 and all(v is not None for v in iv[:3]):
                    ref = np.arange(float(iv[0].ravel()[0]), float(iv[1].ravel()[0]),
                                    float(iv[2].ravel()[0]), dtype=np.float32)
                elif op == "ConstantOfShape" and iv and iv[0] is not None:
                    shape = [int(v) for v in iv[0].ravel().tolist()]
                    val = 0.0
                    for a in node.attribute:
                        if a.name == "value":
                            val = float(_nh.to_array(a.t).ravel()[0])
                    ref = np.full(shape, val, dtype=np.float32)
                elif op == "Size":
                    x0 = next(iter(feeds.values())) if feeds else None
                    if x0 is not None:
                        ref = np.asarray(int(np.prod(x0.shape)), dtype=np.int64)
                elif op == "DequantizeLinear":
                    # xq 常常是 initializer（模型里没有动态输入）
                    x0 = next(iter(feeds.values())) if feeds else (
                        ini.get(node.input[0]) if node.input and node.input[0] in ini else None)
                    if x0 is not None:
                        sc = float(iv[1].ravel()[0]) if len(iv) > 1 and iv[1] is not None else 1.0
                        zp = float(iv[2].ravel()[0]) if len(iv) > 2 and iv[2] is not None else 0.0
                        ref = (x0.astype(np.float32) - zp) * sc
                if ref is not None:
                    rec["ref_shape"] = list(np.asarray(ref).shape)
                    rec["ref_manual"] = True
            except Exception:
                pass

        # 2) 我们的三分类
        try:
            r = report(path)
        except Exception:
            rec["class"] = "invalid"
            rec["error"] = traceback.format_exc().splitlines()[-1][:160]
            rows[op] = rec
            print(f"{op:22s} report_error")
            continue

        if r.get("dynamic_blocked"):
            rec["class"] = "dynamic_blocked"
        elif r.get("frontend_blocked"):
            rec["class"] = "frontend_blocked"
            rec["detail"] = r.get("blocked_op")
        elif r.get("error"):
            rec["class"] = "npu_unsupported"
            rec["detail"] = r.get("error")
        elif r.get("layers_fallback"):
            rec["class"] = "npu_unsupported"
            rec["detail"] = r.get("fallback_by_type")
        else:
            rec["class"] = "supported"
            # 有输入却没有参考值 → 无法对拍，不能算「已验证支持」
            if feeds and ref is None:
                rec["class"] = "supported_unverified"
            rec["layers"] = r.get("layers_total")
            # 3) 真跑一次 NPU 对拍
            if ref is not None:
                try:
                    import npuforge as nf

                    seed = {k: v.copy() for k, v in feeds.items()
                            if not any(i.name == k for i in onnx.load(path).graph.initializer)}
                    if not seed:
                        # 只依赖形状/常量的算子（Size 等）：拿图的输入形状造零输入即可
                        mg = onnx.load(path)
                        for i in mg.graph.input:
                            dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
                            seed[i.name] = np.zeros(dims, dtype=np.float32)
                        if seed:
                            rec["synthetic_feeds"] = True
                    g = nf.load(path, device="npu")
                    got = g.run(seed)
                    got = list(got.values())[0] if isinstance(got, dict) else got
                    a = np.asarray(got, np.float64).reshape(-1)
                    b = np.asarray(ref, np.float64).reshape(-1)
                    if a.size == b.size:
                        na, nb = np.linalg.norm(a), np.linalg.norm(b)
                        if na == 0 and nb == 0:
                            # 两边都是全零（ConstantOfShape 的 0 填充）：余弦无定义，
                            # 按"逐元素相等"判，不能算成 cos=0
                            cos = 1.0 if np.allclose(a, b) else 0.0
                        else:
                            cos = float(a @ b / (na * nb + 1e-12))
                        rec["cos"] = round(cos, 7)
                    else:
                        rec["cos"] = f"size_mismatch {a.size} vs {b.size}"
                except Exception as e:
                    rec["cos"] = f"run_fail: {type(e).__name__}: {str(e)[:80]}"
        # 只有「cos 是数字且 ≥0.99」才算验证过；跑不起来/形状不对一律退回 unsupported，
        # 否则会把编译通过但执行失败的算子算进分子（RoiAlign/NonZero 就踩过这个）
        cos = rec.get("cos")
        if rec["class"] == "supported" and not (isinstance(cos, (int, float)) and cos >= 0.99):
            rec["class"] = "npu_unsupported"
            rec["detail"] = str(cos)[:100]
        rows[op] = rec
        print(f"{op:22s} {rec['class']:18s} cos={rec.get('cos')}")

    tally = {}
    for r in rows.values():
        tally[r["class"]] = tally.get(r["class"], 0) + 1
    denom = sum(v for k, v in tally.items() if k != "invalid")
    sup = tally.get("supported", 0)
    summary = {"tally": tally, "denominator": denom, "supported": sup,
               "coverage": (sup / denom) if denom else None, "cases": rows}
    json.dump(summary, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n", tally, f"覆盖率 {sup}/{denom} = {summary['coverage']}")
    print("写出", OUT_JSON)


if __name__ == "__main__":
    main()
