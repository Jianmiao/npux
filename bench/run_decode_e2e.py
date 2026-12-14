"""Qwen3.5-4B 端到端逐 token decode：32 层全 state/KV cache，无重算。

每 token：24 个 linear 层走 prefix_dec(NPU) → recur_step(CPU, f32 state) → suffix_dec(NPU)
          8 个 full 层走 dec_full(NPU, past-KV bucket)。
参考：整段 prefill（同图，full 层 mask 修正为 -inf 语义）。
"""
import argparse
import json
import os
import time

import numpy as np
import onnx
import openvino as ov
import torch
from onnx import numpy_helper
from safetensors import safe_open

import bf16_embed
from build_decode_graphs import DEC, OUT
from dbg_full_decode_multi import ref_model

MODEL = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
LINEAR = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30]
FULL = [3, 7, 11, 15, 19, 23, 27, 31]
NEG = -65504.0


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def compile_onnx(path, dev):
    core = ov.Core()
    if path.endswith(".bytes"):
        data = open(path[:-6], "rb").read()
        mdl = core.read_model(model=data, weights=data)
    else:
        mdl = core.read_model(path)
    return core.compile_model(mdl, dev)


def patch_bytes(src, dst, seq):
    """生成 mask 修正为 -inf 的整段图（内存版落临时文件）。"""
    m = onnx.load(src)
    data = ref_model(m)
    open(dst, "wb").write(data)
    return dst


def rope_tables(li=3, seq=8):
    m = onnx.load(os.path.join(OUT, f"chain_L{li}_seq{seq}_sim.onnx"))
    init = {t.name: t for t in m.graph.initializer}
    c = numpy_helper.to_array(init["onnx::Mul_537"]).astype(np.float16)
    s = numpy_helper.to_array(init["onnx::Mul_538"]).astype(np.float16)
    return c, s


def final_norm_weight():
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json"), encoding="utf-8"))
    with safe_open(os.path.join(MODEL, idx["weight_map"]["model.language_model.norm.weight"]),
                   framework="pt") as f:
        return f.get_tensor("model.language_model.norm.weight").float().numpy()


def probe():
    for nm in ("dec_prefix_L0", "recur_step_L0", "dec_suffix_L0"):
        p = os.path.join(DEC, nm + ".onnx")
        m = ov.Core().read_model(p)
        print(nm, "in:", [i.get_any_name() for i in m.inputs], "out:", [o.get_any_name() for o in m.outputs])
    p = os.path.join(DEC, "dec_full_L3_kv32.onnx")
    m = ov.Core().read_model(p)
    print("dec_full in:", [i.get_any_name() for i in m.inputs], "out:", [o.get_any_name() for o in m.outputs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="你好，介绍一下你自己")
    ap.add_argument("--kv", type=int, default=32)
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--max-token", type=int, default=8)
    ap.add_argument("--int8", type=int, default=0)
    a = ap.parse_args()
    if a.probe:
        probe()
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok(a.text, return_tensors="pt").input_ids
    n = min(int(ids.shape[1]), a.max_token)
    ids = ids[:, :n]
    seq = 8
    if n < seq:
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 248044
        ids = torch.cat([ids, torch.full((1, seq - n), pad_id, dtype=ids.dtype)], dim=1)
        n = seq
    print("tokens", n, tok.convert_ids_to_tokens(ids[0].tolist()), flush=True)
    h = bf16_embed.rows(ids).astype(np.float16)

    # ---------- 参考：整段 prefill ----------
    core = ov.Core()
    tmp = os.path.join(DEC, "_ref_tmp.onnx")
    h_ref = h.copy()
    ref_layers = []
    t0 = time.time()
    for li in range(32):
        pre = rec = suf = net = None
        if li in LINEAR:
            src = os.path.join(OUT, f"split_L{li}_seq8")
            pre = core.compile_model(core.read_model(os.path.join(src, "prefix.onnx")), "CPU")
            rec = core.compile_model(core.read_model(os.path.join(src, "recur.onnx")), "CPU")
            suf = core.compile_model(core.read_model(os.path.join(src, "suffix.onnx")), "CPU")
            po = [np.asarray(pre([h_ref])[pre.outputs[i]]) for i in range(6)]
            y = rec(po)[rec.outputs[0]]
            h_ref = np.asarray(suf([h_ref, y])[suf.outputs[0]]).astype(np.float16)
        else:
            patch_bytes(os.path.join(OUT, f"chain_L{li}_seq8_sim.onnx"), tmp, 8)
            net = core.compile_model(core.read_model(tmp), "CPU")
            h_ref = np.asarray(net([h_ref])[net.outputs[0]]).astype(np.float16)
        ref_layers.append(h_ref.copy())
        del pre, rec, suf, net
    ref_s = time.time() - t0
    x = h_ref[0, n - 1].astype(np.float32)
    ms = np.mean(x * x, keepdims=True)
    logits_ref = bf16_embed.logits(x / np.sqrt(ms + 1e-6) * final_norm_weight())
    print(f"ref prefill {ref_s:.1f}s", flush=True)

    # ---------- decode ----------
    t0 = time.time()
    nets = {}
    base = os.path.join(DEC, "i8") if a.int8 else DEC
    for li in range(32):
        if li in LINEAR:
            nets[li] = (
                compile_onnx(os.path.join(base, f"dec_prefix_L{li}.onnx"), "NPU"),
                compile_onnx(os.path.join(DEC, f"recur_step_L{li}.onnx"), "CPU"),
                compile_onnx(os.path.join(base, f"dec_suffix_L{li}.onnx"), "NPU"),
            )
        else:
            nets[li] = compile_onnx(os.path.join(base, f"dec_full_L{li}_kv{a.kv}.onnx"), "NPU")
    print(f"preload {time.time()-t0:.1f}s", flush=True)

    cos_t, sin_t = rope_tables(3, 8)
    conv = {li: np.zeros((1, 8192, 3), np.float16) for li in LINEAR}
    state = {li: np.zeros((1, 32, 128, 128), np.float32) for li in LINEAR}
    kbuf = {li: np.zeros((1, 16, a.kv, 256), np.float16) for li in FULL}
    vbuf = {li: np.zeros((1, 16, a.kv, 256), np.float16) for li in FULL}
    mask_idx = np.zeros((16, 3), np.int64)
    mask_idx[:, 1] = np.arange(16)

    outs = []
    layer_cos = {li: [] for li in range(32)}
    t_all = time.perf_counter()
    for t in range(n):
        ht = h[:, t : t + 1]
        mask = np.full((1, 1, 1, a.kv), NEG, np.float16)
        mask[0, 0, 0, : t + 1] = 0.0
        mask_idx[:, 2] = t
        for li in range(32):
            if li in LINEAR:
                pre, rec, suf = nets[li]
                po = pre([ht, conv[li]])
                conv[li] = np.asarray(po[pre.outputs[6]])
                q, k, v, b, g, z = [np.asarray(po[pre.outputs[i]], np.float32) for i in range(6)]
                so = rec([q, k, v, b, g, z, state[li]])
                state[li] = np.asarray(so[rec.outputs[1]])
                y = np.asarray(so[rec.outputs[0]]).reshape(1, 1, 4096)
                ht = np.asarray(suf([ht, y])[suf.outputs[0]]).astype(np.float16)
            else:
                r = nets[li]({
                    "hidden": ht, "past_k": kbuf[li], "past_v": vbuf[li],
                    "cos": cos_t[:, :, t : t + 1], "sin": sin_t[:, :, t : t + 1],
                    "mask": mask, "pos_idx": mask_idx,
                })
                kbuf[li] = np.asarray(r[nets[li].outputs[1]])
                vbuf[li] = np.asarray(r[nets[li].outputs[2]])
                ht = np.asarray(r[nets[li].outputs[0]]).reshape(1, 1, 2560).astype(np.float16)
            layer_cos[li].append(cos(ht, ref_layers[li][:, t : t + 1]))
        outs.append(ht)
    per_token = (time.perf_counter() - t_all) * 1000 / n
    h_dec = np.concatenate(outs, axis=1)

    x = h_dec[0, n - 1].astype(np.float32)
    ms = np.mean(x * x, keepdims=True)
    logits_dec = bf16_embed.logits(x / np.sqrt(ms + 1e-6) * final_norm_weight())

    print("\n=== per-layer min cos (over tokens) ===")
    bad = []
    for li in range(32):
        mn = min(layer_cos[li])
        tag = "linear" if li in LINEAR else "full"
        print(f"L{li:02d} {tag:6s} {mn:.6f}")
        if mn < 0.999:
            bad.append(li)
    print("\nHIDDEN_ALL", f"{cos(h_dec, h_ref):.9f}")
    print("LOGITS_COS", f"{cos(logits_dec, logits_ref):.9f}")
    tr = np.argsort(logits_ref)[-5:][::-1]
    td = np.argsort(logits_dec)[-5:][::-1]
    print("top5_ref", [(int(i), tok.decode([int(i)])) for i in tr])
    print("top5_dec", [(int(i), tok.decode([int(i)])) for i in td])
    print(f"PER_TOKEN_MS {per_token:.1f}  (n={n}, layers=32)")
    print("bad_layers", bad)


if __name__ == "__main__":
    main()