"""P6：真实 HF checkpoint（非自造随机 sd）× safetensors / pth / gguf 三容器。

每模型三件事：
  1. nf.load 直接吃真实权重（键名映射、真实形状、head_dim/final norm 等结构差异）
  2. nf CPU 输出对 transformers 的 last_hidden_state，cos ≥0.9999
  3. nf NPU 对 nf CPU，cos ≥0.9999（f16 粒度）

模型：hf-internal-testing/tiny-random-LlamaForCausalLM、trl-internal-testing/tiny-Qwen2ForCausalLM-2.5、
hf-internal-testing/tiny-random-BertModel（原仓库只有 pytorch_model.bin，脚本外已转 safetensors）。
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf  # noqa: E402
from npuforge.formats import gguf_fmt, safetensors_fmt, torch_fmt  # noqa: E402

ART = os.path.join(ROOT, "bench", "artifacts", "hf")
DIRS = {
    "llama": ("tiny-random-LlamaForCausalLM", "AutoModelForCausalLM"),
    "qwen2": ("tiny-Qwen2ForCausalLM-2.5", "AutoModelForCausalLM"),
    "bert": ("tiny-random-BertModel", "AutoModel"),
}
SEQ = 16


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def write_gguf(path, arch, cfg, sd):
    from gguf import GGUFWriter

    w = GGUFWriter(path, arch)
    w.add_block_count(int(cfg["num_hidden_layers"]))
    w.add_embedding_length(int(cfg["hidden_size"]))
    w.add_head_count(int(cfg["num_attention_heads"]))
    if cfg.get("num_key_value_heads"):
        w.add_head_count_kv(int(cfg["num_key_value_heads"]))
    w.add_feed_forward_length(int(cfg["intermediate_size"]))
    w.add_layer_norm_eps(float(cfg.get("rms_norm_eps") or cfg.get("layer_norm_eps") or 1e-6))
    w.add_key_length(int(cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]))
    w.add_rope_freq_base(float(cfg.get("rope_theta", 10000.0)))
    skipped = []
    for k, v in sd.items():
        # embeddings.position_ids 这类 int64 索引常量 GGUF 不支持，构造器也不读，
        # 跳过并记录，不偷偷改类型。
        if np.asarray(v).dtype == np.int64:
            skipped.append(k)
            continue
        w.add_tensor(k, np.ascontiguousarray(v))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return skipped


rep = {"seq": SEQ, "models": {}}
import transformers  # noqa: E402

for arch, (folder, cls) in DIRS.items():
    d = os.path.join(ART, folder)
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    row = {"folder": folder, "hidden": cfg["hidden_size"], "layers": cfg["num_hidden_layers"],
           "formats": {}}

    # HF 模型先立起来：bert 的输入必须由它自己的 embedding（含 embedding LayerNorm）生成，
    # 否则和构造器的输入定义不一致；causal 模型用随机 hidden 即可。
    klass = getattr(transformers, cls)
    tm = klass.from_pretrained(d, attn_implementation="eager").float()
    ids = None
    if arch == "bert":
        ids = torch.randint(0, cfg.get("vocab_size", 1000), (1, SEQ))
        with torch.no_grad():
            x = tm.embeddings(input_ids=ids).detach().numpy().astype(np.float32)
    else:
        x = np.random.RandomState(7).randn(1, SEQ, cfg["hidden_size"]).astype(np.float32)
    with torch.no_grad():
        if arch == "bert":
            ref = tm(input_ids=ids).last_hidden_state.numpy()
        else:
            ref = tm.model(inputs_embeds=torch.from_numpy(x)).last_hidden_state.numpy()
    del tm

    # 容器：原始 safetensors + 转出的 pth/gguf
    sd = safetensors_fmt.load(os.path.join(d, "model.safetensors"))
    files = {"safetensors": os.path.join(d, "model.safetensors")}
    pth = os.path.join(d, f"model_{arch}.pth")
    torch_fmt.save(pth, sd)
    files["pth"] = pth
    gg = os.path.join(d, f"model_{arch}.gguf")
    skipped = write_gguf(gg, arch, cfg, sd)
    files["gguf"] = gg
    if skipped:
        row["gguf_skipped"] = skipped

    for fmt, path in files.items():
        frow = {}
        for dev in ("cpu", "npu"):
            try:
                m = nf.load(path, config=cfg, device=dev, buckets=[SEQ])
                frow[dev] = np.asarray(list(m.run({"hidden": x}).values())[0])
                m.close()
            except Exception as e:  # noqa: BLE001
                frow[dev] = None
                frow[f"{dev}_error"] = str(e).strip().splitlines()[-1][:140]
        if frow.get("cpu") is None or frow.get("npu") is None:
            row["formats"][fmt] = {"ok": False, "cpu_error": frow.get("cpu_error"),
                                   "npu_error": frow.get("npu_error")}
            print(f"{arch:<6} {fmt:<12} 失败 cpu={frow.get('cpu_error')} npu={frow.get('npu_error')}")
            continue
        cv = cos(frow["cpu"], ref)
        nv = cos(frow["npu"], frow["cpu"])
        shape_ok = list(frow["npu"].shape) == [1, SEQ, cfg["hidden_size"]]
        ok = bool(cv >= 0.9999 and nv >= 0.9999 and shape_ok)
        row["formats"][fmt] = {"cpu_vs_hf": round(cv, 10), "npu_vs_cpu": round(nv, 10),
                               "max_abs_vs_hf": float(np.abs(frow["cpu"].astype(np.float64) - ref).max()),
                               "shape": list(frow["npu"].shape), "ok": ok}
        print(f"{arch:<6} {fmt:<12} cpu-hf={cv:.10f} npu-cpu={nv:.10f} ok={ok}")

    row["pass"] = all(v.get("ok") for v in row["formats"].values()) and len(row["formats"]) == 3
    rep["models"][arch] = row

json.dump(rep, open(os.path.join(ROOT, "bench", "p6_hf.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
allpass = all(m.get("pass") for m in rep["models"].values())
print("total pass:", allpass, "-> bench/p6_hf.json")
