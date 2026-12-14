"""suffix 图权重归属核对：拿 HF 权重去认领每个 slot，看注入时是不是挂错了名字。"""

import glob
import json
import os

import numpy as np
import onnx

from npuforge.formats import safetensors_fmt

HF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
DEC = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def hf_tensor(keys, shard_map, name):
    path = os.path.join(HF, shard_map[name])
    d = safetensors_fmt.load(path, dtype="float16")
    return d[name].astype(np.float32)


def main():
    idx = json.load(open(os.path.join(HF, "model.safetensors.index.json")))["weight_map"]
    P = "model.language_model.layers.0."
    cands = {
        "gate_proj": P + "mlp.gate_proj.weight",
        "up_proj": P + "mlp.up_proj.weight",
        "down_proj": P + "mlp.down_proj.weight",
        "out_proj": P + "linear_attn.out_proj.weight",
        "post_ln": P + "post_attention_layernorm.weight",
        "in_ln": P + "input_layernorm.weight",
    }
    ref = {}
    for k, name in cands.items():
        if name in idx:
            ref[k] = hf_tensor(None, idx, name)
    print("HF 候选:", {k: v.shape for k, v in ref.items()})

    m = onnx.load(os.path.join(DEC, "dec_suffix_L0.onnx"), load_external_data=False)
    for i in m.graph.initializer:
        d = list(i.dims)
        if len(d) != 2 or min(d) < 2560:
            continue
        w = onnx.numpy_helper.to_array(i).astype(np.float32)
        print(f"\n{i.name}  {d}")
        for k, v in ref.items():
            if v.ndim != 2:
                continue
            for tag, ww in (("原样", w), ("转置", w.T)):
                if ww.shape == v.shape:
                    print(f"   {k:10s} {tag}  cos={cos(ww, v):+.4f}")


if __name__ == "__main__":
    main()