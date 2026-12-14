"""P3-4 blob 兼容性预检：真实 blob 通过，伪造不匹配必须拦下。"""
import json
import os
import sys

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.compat import CompatError, check_blob, read_compatibility  # noqa: E402

rep = {}
p = os.path.join(ROOT, "bench", "ir", "resnet18_nf.blob")
rep["real_blob"] = check_blob(p)
print("[1] 真实 blob:", rep["real_blob"]["blob"])

rep["mismatch"] = {}
try:
    check_blob(p, runtime={"compiler": "9.9", "npu": "3720"})
    rep["mismatch"]["compiler"] = "NO_ERROR(坏)"
except CompatError as e:
    rep["mismatch"]["compiler"] = str(e)[:140]
try:
    check_blob(p, runtime={"compiler": "8.4", "npu": "4000"})
    rep["mismatch"]["platform"] = "NO_ERROR(坏)"
except CompatError as e:
    rep["mismatch"]["platform"] = str(e)[:140]
print("[2] 伪造不匹配:", rep["mismatch"])

json.dump(rep, open(os.path.join(ROOT, "bench", "p3_compat.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("saved -> bench/p3_compat.json")
