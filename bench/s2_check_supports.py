"""校验 supports() 的判据链：QueryNetwork 优先 -> 真编译标定兜底 -> 其余一律 False。"""
import json
import os
import sys

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
from npuforge.backends.npu import NpuBackend, capability_table, query_table


class O:
    def __init__(self, t):
        self.type = t


ROOT = r"E:\Intel NPU推理后端自建"
b = NpuBackend()
qn = query_table()
cap = capability_table()

print("QueryNetwork 表:", len(qn), " 其中支持", sum(1 for v in qn.values() if v.get("query_ok")))
print("真编译标定表:", len(cap), " 其中通过", sum(1 for v in cap.values() if v.get("ok")))

bad = [k for k in cap if cap[k].get("ok") and not b.supports(O(k))]
print("编译通过但 supports 判 False:", bad)

# 两张表口径必须一致
cap_path = os.path.join(ROOT, "bench", "s2_op_capability.json")
mismatch = []
for k in qn:
    if k in cap:
        if bool(qn[k].get("query_ok")) != bool(cap[k].get("ok")):
            mismatch.append({"op": k, "query": qn[k].get("query_ok"), "compile": cap[k].get("ok")})
print("QueryNetwork 与真编译冲突:", len(mismatch), mismatch)

# 未标定算子必须一律 False（已删除手写白名单兜底）
probe = ("Split", "Sigmoid", "Gelu", "ConvTranspose", "LSTM")
print("未标定算子:", [(k, b.supports(O(k))) for k in probe])
assert all(not b.supports(O(k)) for k in probe if k not in qn and k not in cap)

rec = {"qn_total": len(qn), "qn_supported": sum(1 for v in qn.values() if v.get("query_ok")),
       "cap_total": len(cap), "cap_ok": sum(1 for v in cap.values() if v.get("ok")),
       "compile_true_supports_false": bad, "qn_vs_compile_mismatch": mismatch,
       "uncalibrated_probe": {k: b.supports(O(k)) for k in probe}}
p = os.path.join(ROOT, "bench", "s2_check_supports.json")
json.dump(rec, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved ->", p)
