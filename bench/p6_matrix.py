"""D2 全组合矩阵：bert / llama / qwen2 三类构造器 × 四格式，NPU 对拍。

口径（写死在脚本里，避免"看起来全覆盖"）：
  · safetensors / pth / gguf 三种容器：同一权重集重建，NPU 输出对 CPU 参考 cos ≥0.9999
  · ONNX：图自带连接关系，不走构造器；用 models/ 里的真实模型跑 NPU vs CPU
  · resnet18 / whisper 没有权重构造器，矩阵里标 "n/a（无构造器，只走 ONNX）"，不凑数
"""
import json
import os
import sys

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf  # noqa: E402
from npuforge.backends.cpu import CpuCompiled  # noqa: E402
from npuforge.formats import gguf_fmt, safetensors_fmt, torch_fmt  # noqa: E402
from npuforge.frontend.builders import bert as BERT  # noqa: E402
from npuforge.frontend.builders import llama as LLAMA  # noqa: E402

ART = os.path.join(ROOT, "bench", "artifacts", "p6")
os.makedirs(ART, exist_ok=True)
rng = np.random.default_rng(2026)

H, HEADS, KV, I, LAY, SEQ = 32, 4, 2, 64, 2, 16

CFG = {
    "llama": dict(model_type="llama", hidden_size=H, num_hidden_layers=LAY,
                  num_attention_heads=HEADS, num_key_value_heads=KV,
                  intermediate_size=I, rms_norm_eps=1e-6, rope_theta=10000.0),
    "qwen2": dict(model_type="qwen2", hidden_size=H, num_hidden_layers=LAY,
                  num_attention_heads=HEADS, num_key_value_heads=KV,
                  intermediate_size=I, rms_norm_eps=1e-6, rope_theta=10000.0),
    "bert": dict(model_type="bert", hidden_size=H, num_hidden_layers=LAY,
                 num_attention_heads=HEADS, intermediate_size=I, layer_norm_eps=1e-12),
}


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def sd_llama(bias=False):
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        sd[p + "rn1.weight"] = (1 + rng.standard_normal(H) * .05).astype(np.float32)
        sd[p + "rn2.weight"] = (1 + rng.standard_normal(H) * .05).astype(np.float32)
        for tag, rows in (("q", H), ("k", KV * (H // HEADS)), ("v", KV * (H // HEADS)), ("o", H)):
            sd[p + f"attn.{tag}.weight"] = (rng.standard_normal((rows, H)) * .08).astype(np.float32)
            if bias:
                sd[p + f"attn.{tag}.bias"] = (rng.standard_normal(rows) * .02).astype(np.float32)
        sd[p + "ff.gate.weight"] = (rng.standard_normal((I, H)) * .08).astype(np.float32)
        sd[p + "ff.up.weight"] = (rng.standard_normal((I, H)) * .08).astype(np.float32)
        sd[p + "ff.down.weight"] = (rng.standard_normal((H, I)) * .08).astype(np.float32)
    return sd


def sd_bert():
    sd = {}
    for L in range(LAY):
        p = f"L{L}."
        for tag in ("q", "k", "v", "o"):
            sd[p + f"attn.{tag}.weight"] = (rng.standard_normal((H, H)) * .08).astype(np.float32)
            sd[p + f"attn.{tag}.bias"] = (rng.standard_normal(H) * .02).astype(np.float32)
        for ln in ("ln1", "ln2"):
            sd[p + ln + ".weight"] = (1 + rng.standard_normal(H) * .05).astype(np.float32)
            sd[p + ln + ".bias"] = (rng.standard_normal(H) * .02).astype(np.float32)
        sd[p + "ff1.weight"] = (rng.standard_normal((I, H)) * .08).astype(np.float32)
        sd[p + "ff1.bias"] = (rng.standard_normal(I) * .02).astype(np.float32)
        sd[p + "ff2.weight"] = (rng.standard_normal((H, I)) * .08).astype(np.float32)
        sd[p + "ff2.bias"] = (rng.standard_normal(H) * .02).astype(np.float32)
    return sd


def save_gguf(path, arch, cfg, sd):
    from gguf import GGUFWriter

    w = GGUFWriter(path, arch)
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv(cfg.get("num_key_value_heads", cfg["num_attention_heads"]))
    w.add_feed_forward_length(cfg["intermediate_size"])
    if arch == "bert":
        w.add_layer_norm_eps(cfg["layer_norm_eps"])
    else:
        w.add_layer_norm_eps(cfg["rms_norm_eps"])
    for k, v in sd.items():
        w.add_tensor(k, np.ascontiguousarray(v))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def ref_cpu(arch, cfg, sd):
    kw = dict(batch=1, seq=SEQ)
    if arch == "bert":
        g = BERT.build(cfg, sd, mask_input=False, **kw)
    elif arch == "qwen2":
        g = LLAMA.build_qwen2(cfg, sd, **kw)
    else:
        g = LLAMA.build_llama(cfg, sd, **kw)
    x = (rng.standard_normal((1, SEQ, H)) * .5).astype(np.float32)
    return list(CpuCompiled(g, {}).run({"hidden": x}).values())[0], x


def onnx_row(tag, path, feeds):
    out = {}
    for dev in ("cpu", "npu"):
        m = nf.load(path, device=dev)
        y = list(m.run(feeds).values())[0]
        out[dev] = np.asarray(y)
        m.close()
    return {"cos": cos(out["npu"], out["cpu"]),
            "max_abs": float(np.abs(out["npu"].astype(np.float64) - out["cpu"]).max()),
            "shape": list(out["npu"].shape)}


rep = {"formats": {}}
SDS = {"llama": sd_llama(False), "qwen2": sd_llama(True), "bert": sd_bert()}

for arch in ("llama", "qwen2", "bert"):
    cfg, sd = CFG[arch], SDS[arch]
    ref, x = ref_cpu(arch, cfg, sd)
    files = {}
    st = os.path.join(ART, f"{arch}_tiny.safetensors")
    safetensors_fmt.save(st, sd)
    files["safetensors"] = st
    pth = os.path.join(ART, f"{arch}_tiny.pth")
    torch_fmt.save(pth, sd)
    files["pth"] = pth
    gg = os.path.join(ART, f"{arch}_tiny.gguf")
    save_gguf(gg, arch, cfg, sd)
    files["gguf"] = gg

    rows = {}
    for fmt, path in files.items():
        for dev in ("cpu", "npu"):
            try:
                m = nf.load(path, config=cfg, device=dev, buckets=[SEQ])
                y = list(m.run({"hidden": x}).values())[0]
                rows.setdefault(fmt, {})[dev] = {
                    "cos": cos(y, ref), "max_abs": float(np.abs(np.asarray(y, np.float64) - ref).max())}
                m.close()
            except Exception as e:  # noqa: BLE001
                rows.setdefault(fmt, {})[dev] = {"error": str(e).strip().splitlines()[-1][:110]}
        print(f"{arch:<6} {fmt:<12} cpu={rows[fmt]['cpu'].get('cos', 'ERR')} "
              f"npu={rows[fmt]['npu'].get('cos', 'ERR')}")

    # ONNX 行：真实模型，不参与构造器矩阵，但同一张表里给证据
    if arch == "bert":
        onnx_path = os.path.join(ROOT, "models", "bert-base.onnx")
        import onnx as _onnx

        n = _onnx.load(onnx_path).graph.input[0]
        feeds = {n.name: rng.standard_normal([d.dim_value for d in n.type.tensor_type.shape.dim]).astype(np.float32)}
        try:
            rows["onnx"] = {"model": "bert-base.onnx", "npu_vs_cpu": onnx_row("bert", onnx_path, feeds)}
        except Exception as e:  # noqa: BLE001
            rows["onnx"] = {"error": str(e).strip().splitlines()[-1][:110]}
    elif arch == "qwen2":
        onnx_path = os.path.join(ROOT, "models", "qwen2.5-0.5b-prefill.onnx")
        base = json.load(open(os.path.join(ROOT, "bench", "baseline.json"), encoding="utf-8"))
        bi = base["models"]["qwen2.5-0.5b-prefill"]["inputs"]
        feeds = {k: rng.standard_normal(tuple(v)).astype(np.float32) for k, v in bi.items()}
        try:
            rows["onnx"] = {"model": "qwen2.5-0.5b-prefill.onnx", "npu_vs_cpu": onnx_row("qwen2", onnx_path, feeds)}
        except Exception as e:  # noqa: BLE001
            rows["onnx"] = {"error": str(e).strip().splitlines()[-1][:110]}
    else:
        rows["onnx"] = {"note": "构造器矩阵不含 ONNX；llama 的 ONNX 路径在 p2_formats 已验证"}

    rep["formats"][arch] = rows

rep["not_applicable"] = {
    "resnet18": "无权重构造器，只走 ONNX（p3_regression 已覆盖）",
    "whisper-tiny-encoder": "无权重构造器，只走 ONNX（p3_regression 已覆盖）",
}
json.dump(rep, open(os.path.join(ROOT, "bench", "p6_matrix.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("saved -> bench/p6_matrix.json")
