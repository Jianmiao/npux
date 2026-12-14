"""P2 四格式端到端：容器一致、数值一致、量化一致、失败路径明确。

判据：
  P2-1 同一权重集（safetensors / pth / gguf）经 loader 重建出的 IR **指纹相同**
  P2-2 三种容器在 NPU 上的输出与 CPU 参考 cos ≥0.9999；ONNX 路径单独比（f16 误差）
  P2-3 int8 权重经 safetensors / pth 往返后逐位一致，量化前后 cos 在标注范围内
  P2-4 格式不支持 / 头损坏 / 缺 config / dtype 不符 → 明确报错，不静默降级
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf  # noqa: E402
from npuforge import loader  # noqa: E402
from npuforge.backends.cpu import CpuCompiled  # noqa: E402
from npuforge.formats import gguf_fmt, safetensors_fmt, torch_fmt  # noqa: E402
from npuforge.frontend.builders import llama as LM  # noqa: E402

ART = os.path.join(ROOT, "bench", "artifacts", "p2")
os.makedirs(ART, exist_ok=True)
rng = np.random.default_rng(41)
H, HEADS, KV, I, LAY = 32, 4, 2, 64, 2

CFG = {"model_type": "llama", "hidden_size": H, "num_hidden_layers": LAY,
       "num_attention_heads": HEADS, "num_key_value_heads": KV,
       "intermediate_size": I, "rms_norm_eps": 1e-6, "rope_theta": 10000.0}


def llama_sd():
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        sd[p + "rn1.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "rn2.weight"] = (1 + rng.standard_normal(H) * 0.05).astype(np.float32)
        sd[p + "attn.q.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "attn.k.weight"] = rng.standard_normal((KV * (H // HEADS), H)).astype(np.float32) * 0.08
        sd[p + "attn.v.weight"] = rng.standard_normal((KV * (H // HEADS), H)).astype(np.float32) * 0.08
        sd[p + "attn.o.weight"] = rng.standard_normal((H, H)).astype(np.float32) * 0.08
        sd[p + "ff.gate.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff.up.weight"] = rng.standard_normal((I, H)).astype(np.float32) * 0.08
        sd[p + "ff.down.weight"] = rng.standard_normal((H, I)).astype(np.float32) * 0.08
    return sd


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def maxabs(a, b):
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


def fingerprint(graph):
    """IR 指纹：算子序列 + 每层 attrs + 权重内容。任一容器换皮都会露馅。"""
    h = hashlib.sha256()
    for op in graph.ops:
        h.update(f"{op.type}|{op.name}|{'^'.join(op.inputs)}|{'^'.join(op.outputs)}|"
                 f"{sorted((k, str(v)) for k, v in op.attrs.items())}".encode())
    for k in sorted(graph.weights):
        arr = np.ascontiguousarray(graph.weights[k])
        h.update(k.encode())
        h.update(str(arr.dtype).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


rep = {}

# ---------------------------------------------------------------- 0. 造四份文件
print("[0] 造 safetensors / pth / gguf / onnx")
sd = llama_sd()
st = os.path.join(ART, "llama_tiny.safetensors")
safetensors_fmt.save(st, sd)
json.dump(CFG, open(os.path.join(ART, "config.json"), "w"), indent=2)
pth = os.path.join(ART, "llama_tiny.pth")
torch_fmt.save(pth, sd)
gg = os.path.join(ART, "llama_tiny.gguf")
from gguf import GGUFWriter  # noqa: E402

w = GGUFWriter(gg, "llama")
w.add_block_count(LAY)
w.add_embedding_length(H)
w.add_head_count(HEADS)
w.add_head_count_kv(KV)
w.add_feed_forward_length(I)
w.add_layer_norm_eps(1e-6)
for k, v in sd.items():
    w.add_tensor(k, np.ascontiguousarray(v))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
_files = {"safetensors": st, "pth": pth, "gguf": gg}
print("   ", {k: os.path.basename(v) for k, v in _files.items()})

# ---------------------------------------------------------------- 1. IR 指纹一致
print("[1] 三种容器重建的 IR 指纹")
fps = {}
for tag, path in _files.items():
    mb, arch, bk = loader.make_builder(path, config=CFG, buckets=[16])
    g = mb(1, 16)
    fps[tag] = fingerprint(g)
    print(f"   {tag:<12} {fps[tag][:16]}… ops={len(g.ops)} weights={len(g.weights)}")
same_fp = len(set(fps.values())) == 1
rep["ir_fingerprint"] = {"same": same_fp, "hashes": fps}
print("   相同:", same_fp)

# ---------------------------------------------------------------- 2. 数值：NPU vs CPU 参考
print("[2] 数值：三种容器在 NPU / CPU 上的输出")
x = (rng.standard_normal((1, 16, H)) * 0.5).astype(np.float32)
ref_g = LM.build_llama(CFG, sd, batch=1, seq=16)
ref = list(CpuCompiled(ref_g, {}).run({"hidden": x}).values())[0]
num = {}
for tag in ("safetensors", "pth", "gguf"):
    row = {}
    for dev in ("cpu", "npu"):
        try:
            m = nf.load(_files[tag], config=CFG, device=dev, buckets=[16])
            got = list(m.run({"hidden": x}).values())[0]
            row[dev] = {"cos": cos(got, ref), "max_abs": maxabs(got, ref),
                        "shape": list(np.asarray(got).shape)}
            m.close()
        except Exception as e:  # noqa: BLE001
            row[dev] = {"error": str(e).strip().splitlines()[-1][:120]}
    num[tag] = row
    print(f"   {tag:<12} cpu cos={row['cpu'].get('cos', 'ERR')} npu cos={row['npu'].get('cos', 'ERR')}")

rep["formats_numeric"] = num

# ---------------------------------------------------------------- 3. 量化往返
print("[3] int8 量化权重经 safetensors / pth 往返")
from npuforge.quant import quantize_per_channel  # noqa: E402

qsd = {}
for k, v in sd.items():
    q, s = quantize_per_channel(v)
    qsd[k + ".q"] = q
    qsd[k + ".scale"] = s.astype(np.float32)
qst = os.path.join(ART, "llama_tiny_int8.safetensors")
qpth = os.path.join(ART, "llama_tiny_int8.pth")
safetensors_fmt.save(qst, qsd)
torch_fmt.save(qpth, qsd)
a = safetensors_fmt.load(qst)
b = torch_fmt.load(qpth)
bitwise = all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in qsd)
rep["quant_roundtrip"] = {"tensors": len(qsd), "bitwise": bool(bitwise),
                          "dtypes": sorted({str(v.dtype) for v in a.values()})}
print("   tensors", len(qsd), "bitwise", bitwise)

# ---------------------------------------------------------------- 4. 失败路径
print("[4] 失败路径")

cases = {}


def expect_error(tag, fn):
    try:
        fn()
        cases[tag] = "NO_ERROR(坏)"
    except Exception as e:  # noqa: BLE001
        cases[tag] = type(e).__name__ + ": " + str(e).strip().splitlines()[-1][:90]


expect_error("未知扩展名", lambda: nf.load(os.path.join(ART, "llama_tiny.bin")))
bad_gg = os.path.join(ART, "bad.gguf")
open(bad_gg, "wb").write(b"NOTGGUF")
expect_error("gguf 头损坏", lambda: nf.load(bad_gg, config=CFG))
bad_st = os.path.join(ART, "bad.safetensors")
open(bad_st, "wb").write(b"\x00" * 8)
expect_error("safetensors 头损坏", lambda: nf.load(bad_st, config=CFG))
# 缺 config 要放到没有 config.json 的目录里测，否则会读到同目录文件
no_cfg_dir = os.path.join(ART, "no_cfg")
os.makedirs(no_cfg_dir, exist_ok=True)
st_nocfg = os.path.join(no_cfg_dir, "llama_tiny.safetensors")
safetensors_fmt.save(st_nocfg, sd)
expect_error("缺 config", lambda: nf.load(st_nocfg, buckets=[16]))
for k, v in cases.items():
    print(f"   {k:<18} {v}")
rep["failure_paths"] = cases

print("[5] ONNX 路径：resnet18 在 CPU / NPU 上的同链路对比")
try:
    import onnx as _onnx
    p_onnx = os.path.join(ROOT, "models", "resnet18.onnx")
    iname = _onnx.load(p_onnx).graph.input[0].name
    xr = np.asarray(rng.standard_normal((1, 3, 224, 224)), np.float32)
    m_cpu = nf.load(p_onnx, device="cpu")
    out_cpu = np.asarray(list(m_cpu.run({iname: xr}).values())[0])
    m_cpu.close()
    m_npu = nf.load(p_onnx, device="npu")
    out_npu = np.asarray(list(m_npu.run({iname: xr}).values())[0])
    m_npu.close()
    rep["onnx_resnet18"] = {"cos": cos(out_npu, out_cpu), "max_abs": maxabs(out_npu, out_cpu),
                            "shape": list(out_npu.shape)}
    print("   cos", rep["onnx_resnet18"]["cos"], "max_abs", rep["onnx_resnet18"]["max_abs"])
except Exception as e:  # noqa: BLE001
    rep["onnx_resnet18"] = {"error": str(e).strip().splitlines()[-1][:110]}
    print("   ERR", rep["onnx_resnet18"]["error"])

json.dump(rep, open(os.path.join(ROOT, "bench", "p2_formats.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("\nsaved -> bench/p2_formats.json")
