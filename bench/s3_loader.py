"""S3-4 验证：nf.load() 四格式 + shape bucketing。

判据分三层：
1. 四格式都能被 nf.load() 打开，且输出的图与「直接调构造器/前端」的图**逐位一致**
   （证明 loader 只是分派，没有偷偷改语义）
2. bucketing 正确性：同一个模型，短输入 pad 到桶后的输出，与「按该长度单独建图」的输出
   在主长度内一致（bert 靠 mask、llama 靠 causal，两条路径分别验）
3. bucketing 效率：连续 100 次变长输入不触发重编译；桶切换耗时可测
"""
import json
import os
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf
from npuforge.backends.cpu import CpuCompiled
from npuforge.formats import gguf_fmt, safetensors_fmt, torch_fmt
from npuforge.frontend.builders import bert as B
from npuforge.frontend.builders import llama as LM

ART = os.path.join(ROOT, "bench", "artifacts", "s3", "loader")
os.makedirs(ART, exist_ok=True)
rng = np.random.default_rng(23)
H, HEADS, KV, I, LAY = 64, 4, 2, 128, 2
HD = H // HEADS
rep = {}

BERT_CFG = {"model_type": "bert", "hidden_size": H, "num_hidden_layers": LAY,
            "num_attention_heads": HEADS, "intermediate_size": I, "layer_norm_eps": 1e-12}
LLAMA_CFG = {"model_type": "llama", "hidden_size": H, "num_hidden_layers": LAY,
             "num_attention_heads": HEADS, "num_key_value_heads": KV,
             "intermediate_size": I, "rms_norm_eps": 1e-6}


def bert_sd():
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        for n in ("q", "k", "v", "o"):
            sd[p + f"attn.{n}.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
            sd[p + f"attn.{n}.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
        for ln in ("ln1", "ln2"):
            sd[p + ln + ".weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
            sd[p + ln + ".bias"] = (rng.standard_normal(H) * 0.02).astype(np.float32)
        sd[p + "ff1.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff1.bias"] = rng.standard_normal(I).astype(np.float32) * 0.02
        sd[p + "ff2.weight"] = rng.standard_normal((H, I)).astype(np.float32) * 0.08
        sd[p + "ff2.bias"] = rng.standard_normal(H).astype(np.float32) * 0.02
    return sd


def llama_sd():
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        sd[p + "rn1.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "rn2.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "attn.q.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "attn.k.weight"] = rng.standard_normal((KV * HD, H)).astype(np.float32) * 0.08
        sd[p + "attn.v.weight"] = rng.standard_normal((KV * HD, H)).astype(np.float32) * 0.08
        sd[p + "attn.o.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "ff.gate.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff.up.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff.down.weight"] = rng.standard_normal((H, I)).astype(np.float32) * 0.08
    return sd


def same(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    d = float(np.abs(a - b).max())
    return {"bitwise": bool(d == 0.0), "max_abs": d,
            "cos": float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))}


# ---------------------------------------------------------------- 1. 造四种文件
print("[1] 造四种格式的 tiny 模型")
bsd, lsd = bert_sd(), llama_sd()

st_path = os.path.join(ART, "bert_tiny.safetensors")
safetensors_fmt.save(st_path, bsd)
json.dump(BERT_CFG, open(os.path.join(ART, "config.json"), "w"), indent=2)

pth_path = os.path.join(ART, "bert_tiny.pth")
torch_fmt.save(pth_path, bsd)

gg_path = os.path.join(ART, "llama_tiny.gguf")
from gguf import GGUFWriter

w = GGUFWriter(gg_path, "llama")
w.add_block_count(LAY)
w.add_embedding_length(H)
w.add_head_count(HEADS)
w.add_head_count_kv(KV)
w.add_feed_forward_length(I)
w.add_layer_norm_eps(1e-6)
for k, v in lsd.items():
    w.add_tensor(k, np.ascontiguousarray(v))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

onnx_path = os.path.join(ART, "tiny_mm.onnx")
from onnx import TensorProto, helper

xn = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 8])
yn = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
wm = helper.make_tensor("W", TensorProto.FLOAT, [8, 4],
                        rng.standard_normal((8, 4)).astype(np.float32))
bm = helper.make_tensor("B", TensorProto.FLOAT, [4], np.zeros(4, np.float32))
nd = helper.make_node("MatMul", ["x", "W"], ["t"])
nd2 = helper.make_node("Add", ["t", "B"], ["y"])
gm = helper.make_graph([nd, nd2], "tiny_mm", [xn], [yn], [wm, bm])
mo = helper.make_model(gm, opset_imports=[helper.make_opsetid("", 13)])
mo.ir_version = 9
import onnx as _onnx

_onnx.save(mo, onnx_path)
print("   files:", [os.path.basename(p) for p in (st_path, pth_path, gg_path, onnx_path)])

# ---------------------------------------------------------------- 2. 四格式等价性
print("[2] nf.load() 与直连前端/构造器逐位对比")
x16 = rng.standard_normal((1, 16, H)).astype(np.float32)

for tag, path in (("safetensors", st_path), ("pth", pth_path)):
    m = nf.load(path, device="cpu", buckets=[16])
    got = m.run({"hidden": x16})
    ref_g = B.build(BERT_CFG, bsd, batch=1, seq=16, mask_input=True)
    ref = CpuCompiled(ref_g, {}).run({"hidden": x16, "attn_mask": np.zeros((1, 1, 1, 16), np.float32)})
    key = list(got)[0]
    rep[f"load_{tag}"] = {"arch": m.arch, "buckets": m.buckets,
                          **same(got[key], ref[key]), "stats": m.summary()}
    print(f"   {tag:<12} {rep[f'load_{tag}'].get('bitwise')} "
          f"max_abs={rep[f'load_{tag}'].get('max_abs'):.3e}")
    m.close()

m = nf.load(gg_path, device="cpu", buckets=[16])
got = m.run({"hidden": x16})
ref_g = LM.build_llama(LLAMA_CFG, lsd, batch=1, seq=16)
ref = CpuCompiled(ref_g, {}).run({"hidden": x16})
key = list(got)[0]
rep["load_gguf"] = {"arch": m.arch, "buckets": m.buckets, **same(got[key], ref[key]),
                    "stats": m.summary()}
print(f"   {'gguf':<12} {rep['load_gguf'].get('bitwise')} "
      f"max_abs={rep['load_gguf'].get('max_abs'):.3e}")
m.close()

m = nf.load(onnx_path, device="cpu")
x = rng.standard_normal((2, 8)).astype(np.float32)
got = m.run({"x": x})
key = list(got)[0]
rep["load_onnx"] = {"arch": m.arch, "buckets": m.buckets, **same(got[key], x @ np.asarray(
    _onnx.numpy_helper.to_array(mo.graph.initializer[0]))), "stats": m.summary()}
print(f"   {'onnx':<12} {rep['load_onnx'].get('bitwise')} "
      f"max_abs={rep['load_onnx'].get('max_abs'):.3e}")
m.close()

# ---------------------------------------------------------------- 3. bucketing 正确性
print("[3] bucketing：pad 到桶后的前 seq 个位置 vs 按该长度单独建图")
BK = [16, 32, 64]
cases = {}
for tag, path, builder, cfg, sd, masked in (
        ("bert", st_path, B.build, BERT_CFG, bsd, True),
        ("llama", gg_path, LM.build_llama, LLAMA_CFG, lsd, False)):
    m = nf.load(path, device="cpu", buckets=BK)
    rec = {}
    for seq in (7, 19, 40, 64):
        xs = rng.standard_normal((1, seq, H)).astype(np.float32)
        got = list(m.run({"hidden": xs}).values())[0]
        kw = dict(mask_input=True) if masked else {}
        ref_g = builder(cfg, sd, batch=1, seq=seq, **kw)
        feed = {"hidden": xs}
        if masked:
            feed["attn_mask"] = np.zeros((1, 1, 1, seq), np.float32)
        ref = CpuCompiled(ref_g, {}).run(feed)
        ref = list(ref.values())[0]
        rec[str(seq)] = {"bucket": m.stats["last_bucket"], **same(got, ref)}
        print(f"   {tag} seq={seq:<3} bucket={m.stats['last_bucket']:<3} "
              f"max_abs={rec[str(seq)]['max_abs']:.3e} cos={rec[str(seq)]['cos']:.9f}")
    rec["summary"] = m.summary()
    cases[tag] = rec
    m.close()
rep["bucketing_correctness"] = cases

# ---------------------------------------------------------------- 3b. 反证：不给 mask
print("[3b] 对照：bert 不喂 mask（全 0）时 pad 污染多大")
g16 = B.build(BERT_CFG, bsd, batch=1, seq=16, mask_input=True)
cg16 = CpuCompiled(g16, {})
g7 = B.build(BERT_CFG, bsd, batch=1, seq=7, mask_input=True)
cg7 = CpuCompiled(g7, {})
xs = rng.standard_normal((1, 7, H)).astype(np.float32)
ref7 = list(cg7.run({"hidden": xs, "attn_mask": np.zeros((1, 1, 1, 7), np.float32)}).values())[0]
pad_x = np.pad(xs, [(0, 0), (0, 9), (0, 0)])
m_nomask = np.zeros((1, 1, 1, 16), np.float32)
m_mask = m_nomask.copy()
m_mask[:, :, :, 7:] = -1e9
out_nomask = list(cg16.run({"hidden": pad_x, "attn_mask": m_nomask}).values())[0][:, :7]
out_mask = list(cg16.run({"hidden": pad_x, "attn_mask": m_mask}).values())[0][:, :7]
rep["pad_masking_ablation"] = {"no_mask_vs_seq7": same(out_nomask, ref7),
                               "with_mask_vs_seq7": same(out_mask, ref7)}
print(f"   无 mask: max_abs={rep['pad_masking_ablation']['no_mask_vs_seq7']['max_abs']:.3e} "
      f"cos={rep['pad_masking_ablation']['no_mask_vs_seq7']['cos']:.6f}")
print(f"   有 mask: max_abs={rep['pad_masking_ablation']['with_mask_vs_seq7']['max_abs']:.3e} "
      f"cos={rep['pad_masking_ablation']['with_mask_vs_seq7']['cos']:.9f}")

# ---------------------------------------------------------------- 4. 100 次变长不重编译
print("[4] 连续 100 次变长输入")
m = nf.load(st_path, device="cpu", buckets=BK)
t0 = time.perf_counter()
for i in range(100):
    seq = int(rng.integers(1, 17))     # 全落在最小桶 16
    xs = rng.standard_normal((1, seq, H)).astype(np.float32)
    m.run({"hidden": xs})
dt = (time.perf_counter() - t0) / 100 * 1000
rep["repeat_100"] = {"compiles": m.stats["compiles"], "runs": m.stats["runs"],
                     "hits": m.stats["bucket_hits"],
                     "avg_ms_incl_pad": round(dt, 3),
                     "pad_elems": m.stats["pad_elems"]}
print(f"   compiles={m.stats['compiles']} runs={m.stats['runs']} "
      f"hits={m.stats['bucket_hits']} avg={dt:.3f}ms")
m.close()

# 桶切换耗时：16 -> 32 -> 64 各第一次要编译，之后只切不编译
m = nf.load(st_path, device="cpu", buckets=BK)
x16b = rng.standard_normal((1, 16, H)).astype(np.float32)
m.run({"hidden": x16b})
sw = {}
for i, seq in enumerate((16, 32, 64, 32, 16)):
    xs = rng.standard_normal((1, seq, H)).astype(np.float32)
    k0 = m.stats["compiles"]
    t0 = time.perf_counter()
    m.run({"hidden": xs})
    sw[f"{i}:{seq}"] = {"compile": m.stats["compiles"] - k0,
                        "total_compiles": m.stats["compiles"],
                        "ms": round((time.perf_counter() - t0) * 1000, 3)}
rep["bucket_switch"] = sw
print("   switch:", sw)
m.close()

# ---------------------------------------------------------------- 5. 自动切分链路
print("[5] device 自动（NPU 优先 + CPU 兜底）：同一 Model 跑两个不同桶")
m = nf.load(st_path, buckets=[16, 32])
rec = {}
for seq in (7, 19):
    xs = rng.standard_normal((1, seq, H)).astype(np.float32)
    got = list(m.run({"hidden": xs}).values())[0]
    ref_g = B.build(BERT_CFG, bsd, batch=1, seq=seq, mask_input=True)
    ref = list(CpuCompiled(ref_g, {}).run(
        {"hidden": xs, "attn_mask": np.zeros((1, 1, 1, seq), np.float32)}).values())[0]
    rec[str(seq)] = {"bucket": m.stats["last_bucket"], **same(got, ref)}
    seg = None
    key = (1, m.stats["last_bucket"])
    cg = m._compiled.get(key)
    seg = getattr(cg, "segment_summary", None)
    seg = seg() if callable(seg) else seg
    rec[str(seq)]["segments"] = seg
    print(f"   seq={seq:<3} bucket={m.stats['last_bucket']:<3} "
          f"cos={rec[str(seq)]['cos']:.9f} max_abs={rec[str(seq)]['max_abs']:.3e} "
          f"segs={seg}")
rec["summary"] = m.summary()
rep["auto_device"] = rec
m.close()

p = os.path.join(ROOT, "bench", "s3_loader.json")
json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nsaved ->", p)
