"""S3-3 验证：gguf 反量化与参照实现逐位对拍。

对拍对象是 gguf 包（llama.cpp 官方 python 绑定，quantize/dequantize 与 C 实现 bit-exact）。
我方实现只读字节、自己算，不调用 gguf 包。

判据：
  - 每种量化类型，我方 dequant 与参照 dequant 逐位一致
  - 量化误差在理论范围（Q8_0 <1%，Q4_0 <5%，k-quant 4bit <8%）
  - IQ 系列与未知类型必须抛错
  - 真 gguf 文件能被我方 reader 打开
"""
import json
import os
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
from npuforge.formats import gguf_fmt as gf

import gguf
from gguf import GGMLQuantizationType as QT

OUT = os.path.join(ROOT, "bench", "artifacts", "s3")
os.makedirs(OUT, exist_ok=True)
res = {"per_type": {}}
rng = np.random.default_rng(1)

CASES = [
    ("Q8_0", QT.Q8_0, 8, 32),
    ("Q4_0", QT.Q4_0, 8, 32),
]

for name, qtype, rows, cols in CASES:
    x = rng.standard_normal((rows, cols)).astype(np.float32) * 0.05
    qbytes = gguf.quantize(x, qtype)
    ref = gguf.dequantize(qbytes, qtype).reshape(-1)

    ttype = int(qtype.value)
    mine = gf.dequant(bytes(qbytes), ttype, x.size)

    bit = bool(np.array_equal(ref, mine))
    rel = float(np.max(np.abs(mine - x.reshape(-1))) /
                max(np.max(np.abs(x)), 1e-9))
    cos = float(np.dot(ref, mine) / (np.linalg.norm(ref) * np.linalg.norm(mine) + 1e-12))
    res["per_type"][name] = {
        "ttype_id": ttype, "bytes": len(qbytes), "elements": int(x.size),
        "bitwise_equal_vs_ref": bit, "cos_vs_ref": cos,
        "max_rel_err_vs_orig": rel, "method": "quantize-then-dequantize",
    }
    print(f"  {name:<5} id={ttype:<3} bytes={len(qbytes):<6} bitwise={bit} cos={cos:.9f} rel_err={rel:.4f}")

# k-quant：参照实现没有 quantize，改用随机合法块字节直接对拍解码。
# 这比量化更严格——任意字节都必须被两边解读成同一个浮点序列。
K_CASES = [("Q4_K", QT.Q4_K, 144), ("Q5_K", QT.Q5_K, 176), ("Q6_K", QT.Q6_K, 210)]
for name, qtype, nbytes in K_CASES:
    nb = 4
    blocks = rng.integers(0, 256, size=(nb, nbytes), dtype=np.uint8)
    # 把 f16 的 d / dmin 位换成有限的小值，避免 NaN 让比较失去意义
    def put_f16(blocks, col, val):
        blocks[:, col:col + 2] = np.frombuffer(np.float16(val).tobytes(), dtype=np.uint8)
    if name in ("Q4_K", "Q5_K"):
        put_f16(blocks, 0, 0.0123)
        put_f16(blocks, 2, -0.0071)
    else:  # Q6_K 的 d 在块尾
        put_f16(blocks, 208, 0.0123)

    raw = blocks.tobytes()
    ref = gguf.dequantize(blocks, qtype).reshape(-1)
    mine = gf.dequant(raw, int(qtype.value), nb * 256)
    bit = bool(np.array_equal(ref, mine))
    rel = float(np.max(np.abs(ref - mine)) / max(np.max(np.abs(ref)), 1e-9))
    res["per_type"][name] = {
        "ttype_id": int(qtype.value), "bytes": len(raw), "elements": nb * 256,
        "bitwise_equal_vs_ref": bit,
        "max_abs_diff_vs_ref": rel,
        "method": "random-legal-block-bytes",
    }
    print(f"  {name:<5} id={int(qtype.value):<3} bytes={len(raw):<6} bitwise={bit} max_diff={rel:.3e}")

# F16 / BF16 直读
f16 = rng.standard_normal((16, 16)).astype(np.float16)
mine = gf.dequant(f16.tobytes(), 1, f16.size)
res["per_type"]["F16"] = {"bitwise_equal_vs_ref": bool(np.array_equal(mine, f16.astype(np.float32).reshape(-1)))}
print("  F16   bitwise=", res["per_type"]["F16"]["bitwise_equal_vs_ref"])

u16 = (rng.standard_normal((16, 16)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
mine = gf.dequant(u16.tobytes(), 30, u16.size)
ref_bf = (u16.astype(np.uint32) << 16).view(np.float32).reshape(-1)
res["per_type"]["BF16"] = {"bitwise_equal_vs_ref": bool(np.array_equal(mine, ref_bf))}
print("  BF16  bitwise=", res["per_type"]["BF16"]["bitwise_equal_vs_ref"])

# 不支持的类型必须抛错
rejects = {}
for tid in (16, 17, 21, 6, 99):
    try:
        gf.dequant(b"\x00" * 512, tid, 256)
        rejects[tid] = "no_error"
    except ValueError as e:
        rejects[tid] = str(e)[:60]
res["reject_unsupported"] = rejects
print("  拒绝不支持类型:", {k: (v if v == "no_error" else "raised") for k, v in rejects.items()})

# 真 gguf 文件：用参照 writer 写，我方 reader 读
try:
    from gguf import GGUFWriter

    p = os.path.join(OUT, "ref_written.gguf")
    w = GGUFWriter(p, "llama")
    w.add_name("tiny")
    w.add_block_count(2)
    w.add_embedding_length(64)
    a = rng.standard_normal((64, 32)).astype(np.float32) * 0.1
    b = rng.standard_normal((64,)).astype(np.float32)
    w.add_tensor("blk.0.attn_q.weight", a)
    w.add_tensor("blk.0.attn_norm.weight", b)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    f = gf.GGUFFile(p)
    got = f.tensor("blk.0.attn_q.weight")
    gotb = f.tensor("blk.0.attn_norm.weight")
    res["file_read"] = {
        "summary": f.summary(),
        "hyper": {k: v for k, v in f.hyper().items() if not isinstance(v, list)},
        "w_equal": bool(np.array_equal(got, a)),
        "b_equal": bool(np.array_equal(gotb, b)),
        "shape_ok": tuple(got.shape) == tuple(a.shape),
    }
    print("  真 gguf 读取:", res["file_read"]["w_equal"], res["file_read"]["b_equal"],
          res["file_read"]["summary"]["arch"], res["file_read"]["summary"]["types"])
except Exception as e:
    import traceback
    traceback.print_exc()
    res["file_read"] = {"error": f"{type(e).__name__}: {e}"}
    print("  真 gguf 读取失败:", e)

p_out = os.path.join(ROOT, "bench", "s3_gguf.json")
json.dump(res, open(p_out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
allbit = all(v.get("bitwise_equal_vs_ref", False) for v in res["per_type"].values())
print("\n全部类型逐位一致:", allbit)
print("saved ->", p_out)
