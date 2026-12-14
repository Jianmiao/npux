"""P1-1 验证：Einsum 拆解后，NPU 实跑结果与 numpy 参考对拍。

覆盖 attention 形状（qk^T 与 attn@v 两个 einsum）、批量矩阵乘、外积、求和、转置。
每个用例都走完整链路：ONNX 建模 → nf.load → NPU 执行 → 与 numpy einsum 比 cos。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "bench" / "p1_einsum.json"


def _model(path, eq, shapes, xname="x", yname=None):
    """建一个单 Einsum 的 ONNX 模型（可带常量第二操作数）。"""
    inits, ins = [], []
    names = []
    for i, s in enumerate(shapes):
        if i == 0:
            ins.append(helper.make_tensor_value_info(xname, TensorProto.FLOAT, list(s)))
            names.append(xname)
        else:
            # 第二操作数走常量，贴近 attention 里的 k^T / v
            nm = f"w{i}"
            names.append(nm)
            inits.append(numpy_helper.from_array(np.random.rand(*s).astype(np.float32), nm))
    node = helper.make_node("Einsum", names, ["out"], equation=eq)
    outs = [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)]
    g = helper.make_graph([node], "einsum_case", ins, outs, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, path)


CASES = [
    # name, equation, shapes(第一个是网络输入), 说明
    ("matmul", "ij,jk->ik", [(4, 8), (8, 6)], "普通矩阵乘"),
    ("batched", "bij,bjk->bik", [(2, 4, 8), (2, 8, 6)], "批量矩阵乘"),
    ("attention_qk", "bhqd,bhkd->bhqk", [(1, 2, 16, 32), (1, 2, 16, 32)], "QK^T，attention 第一段"),
    ("attention_pv", "bhqk,bhkd->bhqd", [(1, 2, 16, 16), (1, 2, 16, 32)], "attn@V，attention 第二段"),
    ("outer", "i,j->ij", [(8,), (6,)], "外积"),
    ("dot", "i,i->", [(32,), (32,)], "点积归约"),
    ("reduce", "ij->i", [(16, 32)], "按行求和"),
    ("transpose", "ij->ji", [(8, 6)], "二维转置"),
    ("ellipsis", "...ij,...jk->...ik", [(2, 4, 8), (2, 8, 6)], "省略号形式"),
    ("mul", "ij,ij->ij", [(8, 6), (8, 6)], "逐元素乘"),
]


def main():
    import npuforge as nf
    from npuforge.coverage import report

    rows = {}
    for name, eq, shapes, note in CASES:
        p = ROOT / "bench" / "probe_models" / f"einsum_{name}.onnx"
        p.parent.mkdir(parents=True, exist_ok=True)
        _model(p, eq, shapes)
        try:
            m = onnx.load(str(p))
            init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
            x = np.random.rand(*shapes[0]).astype(np.float32)
            ref_vals = [x] + [init[f"w{i}"] for i in range(1, len(shapes))]
            np.random.seed(1234)
            ref = np.einsum(eq, *ref_vals)
        except Exception as e:
            rows[name] = {"status": f"ref_fail: {e}"}
            continue

        cov = report(str(p))
        rec = {"eq": eq, "note": note, "cov_layers": cov.get("layers_total"),
               "cov_npu": cov.get("layers_on_npu"), "frontend_blocked": cov.get("frontend_blocked")}
        try:
            g = nf.load(str(p), device="npu")
            got = g.run({"x": x})
            got = list(got.values())[0] if isinstance(got, dict) else got
            a, b = np.asarray(got, dtype=np.float64).reshape(-1), np.asarray(ref, dtype=np.float64).reshape(-1)
            cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            rec.update({"status": "ok", "shape": list(ref.shape),
                        "cos": round(cos, 7), "max_abs": float(np.max(np.abs(a - b)))})
        except Exception as e:
            import traceback
            rec.update({"status": f"fail: {type(e).__name__}: {str(e)[:80]}",
                        "tb": traceback.format_exc()[-900:]})
        rows[name] = rec
        print(f"{name:14s} {rec['status'][:40]:42s} cos={rec.get('cos')}")

    ok = sum(1 for r in rows.values() if r.get("status") == "ok")
    print(f"\n通过 {ok}/{len(CASES)}")
    OUT.write_text(json.dumps({"cases": rows, "ok": ok, "total": len(CASES)},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print("写出", OUT)
    return 0 if ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
