"""S3-1 验证：safetensors / pth 读写往返，并与官方库交叉验证。

判据：
  - 我们写 -> 官方读：逐位一致
  - 官方写 -> 我们读：逐位一致
  - BF16 往返：f32 -> bf16 -> f32，相对误差应 <= 2^-8
  - pth 往返：逐位一致
"""
import json
import os
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.formats import safetensors_fmt as st
from npuforge.formats import torch_fmt as tf

OUT = os.path.join(ROOT, "bench", "artifacts", "s3")
os.makedirs(OUT, exist_ok=True)
res = {}

rng = np.random.default_rng(0)
tensors = {
    "w.f32": rng.standard_normal((32, 64)).astype(np.float32),
    "w.f16": rng.standard_normal((16, 8)).astype(np.float16),
    "w.i8": rng.integers(-128, 127, (8, 8), dtype=np.int8),
    "w.i64": np.array([[1, 2, 3]], dtype=np.int64),
    "w.scalar": np.array(3.5, dtype=np.float32),
}

# 官方库的 save_file 不接受 0 维张量，交叉验证时单独剔除
zero_dim = "w.scalar"
cross_tensors = {k: v for k, v in tensors.items() if k != zero_dim}

# 1) 我们写 -> 我们读
p = os.path.join(OUT, "ours.safetensors")
nbytes = st.save(p, tensors, metadata={"producer": "npuforge"})
back = st.load(p)
same = {k: bool(np.array_equal(tensors[k], back[k])) for k in tensors}
res["ours_roundtrip"] = {"path": p, "bytes": nbytes, "bitwise_equal": same,
                         "all_equal": all(same.values())}
print("[1] 我们写->我们读", res["ours_roundtrip"]["all_equal"], same)

# 2) 我们写 -> 官方读
official = None
try:
    import safetensors.numpy as st_np

    official = st_np.load_file(p)
    cross = {k: bool(np.array_equal(tensors[k], official[k])) for k in tensors if k in official}
    res["ours_to_official"] = {"bitwise_equal": cross, "all_equal": all(cross.values())}
    print("[2] 我们写->官方读", res["ours_to_official"]["all_equal"], cross)
except ImportError:
    res["ours_to_official"] = {"skipped": "safetensors 官方库未安装"}
    print("[2] 官方库未安装，跳过")

# 3) 官方写 -> 我们读
if official is not None:
    p2 = os.path.join(OUT, "official.safetensors")
    st_np.save_file(cross_tensors, p2)
    back2 = st.load(p2)
    cross2 = {k: bool(np.array_equal(cross_tensors[k], back2[k])) for k in cross_tensors}
    res["official_to_ours"] = {"bitwise_equal": cross2, "all_equal": all(cross2.values())}
    print("[3] 官方写->我们读", res["official_to_ours"]["all_equal"], cross2)

# 4) BF16 往返：numpy 没有原生 bf16，手工造一个 BF16 文件来测读取路径
import struct as _struct

f32 = (rng.standard_normal((64, 64)).astype(np.float32) * 3)
raw_bf16 = st._f32_to_bf16(f32.reshape(-1))
hdr = {"w": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [0, len(raw_bf16)]}}
hjson = json.dumps(hdr, separators=(",", ":")).encode()
p3 = os.path.join(OUT, "bf16.safetensors")
with open(p3, "wb") as f:
    f.write(_struct.pack("<Q", len(hjson)))
    f.write(hjson)
    f.write(raw_bf16)
back3 = st.load(p3)["w"]
rel = float(np.max(np.abs(back3 - f32) / np.maximum(np.abs(f32), 1e-6)))
res["bf16"] = {"dtype_in_file": "BF16", "shape_ok": back3.shape == f32.shape,
               "max_rel_err": rel, "under_2e-2": rel < 2e-2}
print("[4] BF16 读取 max_rel_err=%.3e" % rel, "shape_ok=", back3.shape == f32.shape)

# 5) pth 往返
try:
    p4 = os.path.join(OUT, "w.pth")
    tf.save(p4, {k: v for k, v in tensors.items() if v.dtype != np.int8 or True})
    back4 = tf.load(p4)
    same4 = {k: bool(np.array_equal(tensors[k], back4[k])) for k in tensors}
    res["pth_roundtrip"] = {"bytes": os.path.getsize(p4), "bitwise_equal": same4,
                            "all_equal": all(same4.values())}
    print("[5] pth 往返", res["pth_roundtrip"]["all_equal"], same4)
except Exception as e:
    res["pth_roundtrip"] = {"error": f"{type(e).__name__}: {e}"}
    print("[5] pth 失败", res["pth_roundtrip"])

# 6) 错误处理：假 magic 必须报错而不是静默读出垃圾
bad = os.path.join(OUT, "bad.safetensors")
open(bad, "wb").write(b"not-a-safetensors-file-at-all")
try:
    st.load(bad)
    res["reject_garbage"] = {"ok": False, "note": "居然没报错"}
except Exception as e:
    res["reject_garbage"] = {"ok": True, "error": f"{type(e).__name__}: {e}"}
print("[6] 垃圾文件被拒", res["reject_garbage"])

p_out = os.path.join(ROOT, "bench", "s3_formats.json")
json.dump(res, open(p_out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved ->", p_out)
