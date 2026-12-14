"""整链 padding 无关性：同一段 8 token，seq8 桶（无 pad）vs seq16 桶（8 真实 + 8 pad），
full 层喂 -inf 语义 mask 把 pad 列屏蔽掉，比较最后一个真实 token 的 logits。
"""
import argparse
import json
import os

import numpy as np
import onnx
import openvino as ov
from safetensors import safe_open

import bf16_embed
from build_decode_graphs import DEC, OUT
from run_decode_e2e import LINEAR, compile_onnx, final_norm_weight

MODEL = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
NEG = -65504.0


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def mask_name(li, seq):
    m = onnx.load(os.path.join(OUT, f"chain_L{li}_seq{seq}_mask.onnx"))
    for i in m.graph.input:
        if list(d.dim_value for d in i.type.tensor_type.shape.dim) == [1, 1, seq, seq]:
            return i.name
    raise KeyError(f"L{li} seq{seq} mask input")


def run_bucket(ids, seq, core, logits_net, norm_w):
    n = len(ids)
    h = bf16_embed.rows(np.array([ids + [248044] * (seq - n)], np.int64)).astype(np.float16)
    h = h[:, :seq]
    msk = np.full((1, 1, seq, seq), NEG, np.float16)
    for i in range(n):
        msk[0, 0, i, : i + 1] = 0.0

    for li in range(32):
        if li in LINEAR:
            src = os.path.join(OUT, f"split_L{li}_seq{seq}")
            pre = core.compile_model(core.read_model(os.path.join(src, "prefix.onnx")), "CPU")
            rec = core.compile_model(core.read_model(os.path.join(src, "recur.onnx")), "CPU")
            suf = core.compile_model(core.read_model(os.path.join(src, "suffix.onnx")), "CPU")
            po = [np.asarray(pre([h])[pre.outputs[i]]) for i in range(6)]
            y = rec(po)[rec.outputs[0]]
            h = np.asarray(suf([h, y])[suf.outputs[0]]).astype(np.float16)
        else:
            net = core.compile_model(core.read_model(
                os.path.join(OUT, f"chain_L{li}_seq{seq}_mask.onnx")), "CPU")
            nm = mask_name(li, seq)
            h = np.asarray(net({0: h, nm: msk})[net.outputs[0]]).astype(np.float16)

    x = h[0, n - 1].astype(np.float32)
    ms = np.mean(x * x, keepdims=True)
    xn = x / np.sqrt(ms + 1e-6) * norm_w
    return np.asarray(logits_net([xn.astype(np.float16)[None]])[logits_net.outputs[0]],
                      np.float32).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="你好，介绍一下你自己")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok(a.text).input_ids
    n = len(ids)
    print("tokens", n, flush=True)
    if n > 8:
        raise ValueError("文本超过 8 token，请换短句")

    core = ov.Core()
    logits_net = compile_onnx(os.path.join(DEC, "logits_proj_f16.onnx"), "GPU")
    norm_w = final_norm_weight()

    l8 = run_bucket(ids, 8, core, logits_net, norm_w)
    print("seq8 done", flush=True)
    l16 = run_bucket(ids, 16, core, logits_net, norm_w)
    print("seq16 done", flush=True)

    print("\nLOGITS_COS(seq8 vs seq16+pad屏蔽)", f"{cos(l8, l16):.9f}")
    t8 = np.argsort(l8)[-5:][::-1]
    t16 = np.argsort(l16)[-5:][::-1]
    print("top5 seq8 ", [(int(i), tok.decode([int(i)])) for i in t8])
    print("top5 seq16", [(int(i), tok.decode([int(i)])) for i in t16])
    json.dump({"cos": cos(l8, l16), "top5_seq8": [int(x) for x in t8],
               "top5_seq16": [int(x) for x in t16]},
              open(os.path.join(DEC, "pad_invariance.json"), "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()