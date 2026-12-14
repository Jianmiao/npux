"""P1：OpenVINO 自家 NPU 插件当「神谕」——把「我们的前端债」和「NPU 硬限制」分开。

同一批语料模型，交给 ov::Core + NPU 插件编译：
  · OV 能编译 → vpux 编译器认这个算子，我们前端没接上就是「我们的债」
  · OV 不能编译 → NPU 侧真不支持，属于硬限制（要么分解，要么回退 CPU）

输出 bench/p1_oracle.json：{op: {ours: ..., ov_npu: ok|blocked, reason}}
"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, ".")

CORPUS = "bench/p1_corpus.json"
OUT = "bench/p1_oracle.json"


def _reason(msg: str, op: str) -> str:
    """从 OV 的报错里抠出最有信息量的一句。"""
    low = msg.lower()
    if "not supported" in low or "unsupported" in low:
        return "not_supported"
    if "dynamic" in low or "dimension" in low:
        return "dynamic"
    if "shape" in low and "infer" in low:
        return "shape_infer"
    return "other"


def main():
    import numpy as np
    import onnx
    import openvino as ov

    corpus = json.load(open(CORPUS, encoding="utf-8"))["cases"]
    core = ov.Core()
    rows = {}

    for op, rec in corpus.items():
        if rec.get("class") == "invalid":
            continue
        path = rec["model"]
        r = {"ours": rec.get("class"), "ours_cos": rec.get("cos")}
        try:
            model = core.read_model(path)
            try:
                model.reshape({i.get_any_name(): list(i.get_partial_shape().get_max_shape())
                               for i in model.inputs})
            except Exception:
                pass
            core.compile_model(model, "NPU")
            r["ov_npu"] = "ok"
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            r["ov_npu"] = "blocked"
            r["reason"] = _reason(msg, op)
            # 把 OV 点名的算子抓出来（通常形如 "Operation: xxx of type T"）
            first = [ln for ln in msg.splitlines() if ln.strip()][:6]
            r["detail"] = " | ".join(first)[:300]
        rows[op] = r
        flag = ""
        if r["ours"] != "supported" and r["ov_npu"] == "ok":
            flag = "  <== 我们的债"
        elif r["ours"] == "supported" and r["ov_npu"] == "blocked":
            flag = "  <== 我们能跑但OV说不行（可疑）"
        print(f"{op:22s} ours={r['ours']:18s} ov={r['ov_npu']:8s}{flag}")

    ours_ok = [k for k, v in rows.items() if v["ours"] == "supported"]
    ov_ok = [k for k, v in rows.items() if v["ov_npu"] == "ok"]
    debt = [k for k, v in rows.items() if v["ours"] != "supported" and v["ov_npu"] == "ok"]
    hard = [k for k, v in rows.items() if v["ov_npu"] == "blocked"]
    weird = [k for k, v in rows.items() if v["ours"] == "supported" and v["ov_npu"] == "blocked"]

    summary = {
        "total": len(rows),
        "ours_supported": len(ours_ok), "ov_npu_supported": len(ov_ok),
        "our_debt": sorted(debt), "hard_limit": sorted(hard), "suspicious": sorted(weird),
        "ceiling": len(ov_ok) / len(rows) if rows else None,
        "cases": rows,
    }
    json.dump(summary, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n合计 {len(rows)}：我们 {len(ours_ok)}、OV 神谕 {len(ov_ok)}、我们的债 {len(debt)}、硬限制 {len(hard)}")
    print("写出", OUT)


if __name__ == "__main__":
    main()
