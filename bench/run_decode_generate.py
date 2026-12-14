"""Qwen3.5-4B 在 NPU 上真正逐 token 生成：prompt 逐 token 过 32 层，最后位置取 logits，greedy 续写。

与 run_decode_e2e 共用同一套 decode 图与 cache 结构，只是把「对拍」换成「自回归」。
"""
import argparse
import json
import os
import time

import numpy as np
import openvino as ov
from safetensors import safe_open

import bf16_embed
from build_decode_graphs import DEC
from run_decode_e2e import FULL, LINEAR, compile_onnx, final_norm_weight, rope_tables

NEG = -65504.0


def rope_table(n, theta=1e7, rot=64):
    """标准一维 RoPE 表（纯文本下 mrope 三通道同 position，退化为此）；theta 取自 config。"""
    inv = 1.0 / (theta ** (np.arange(0, rot // 2) * 2 / rot))
    ang = np.arange(n, dtype=np.float32)[:, None] * inv[None, :]
    half = np.concatenate([np.cos(ang), np.cos(ang)], axis=1)
    half_s = np.concatenate([np.sin(ang), np.sin(ang)], axis=1)
    return (half.astype(np.float16)[None, None], half_s.astype(np.float16)[None, None])


def _peak_gb():
    """当前进程峰值工作集（GB），给 D4 的 ≤10GB 门禁用。"""
    try:
        import psutil
        return psutil.Process().memory_info().peak_wset / 2 ** 30
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="你好，介绍一下你自己")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--kv", type=int, default=32)
    ap.add_argument("--greedy", type=int, default=1)
    ap.add_argument("--logits-dev", default="GPU")
    ap.add_argument("--int8", type=int, default=0)
    ap.add_argument("--logits-int8", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf")
    ids = tok(a.text).input_ids
    n_prompt = len(ids)
    print("prompt tokens", n_prompt, flush=True)

    t0 = time.time()
    nets = {}
    base = os.path.join(DEC, "i8") if a.int8 else DEC
    if a.int8:
        print("using int8 decode graphs", flush=True)
    for li in range(32):
        if li in LINEAR:
            nets[li] = (
                compile_onnx(os.path.join(base, f"dec_prefix_L{li}.onnx"), "NPU"),
                compile_onnx(os.path.join(base, f"recur_step_L{li}.onnx")
                             if not a.int8 else os.path.join(DEC, f"recur_step_L{li}.onnx"), "CPU"),
                compile_onnx(os.path.join(base, f"dec_suffix_L{li}.onnx"), "NPU"),
            )
        else:
            nets[li] = compile_onnx(os.path.join(base, f"dec_full_L{li}_kv{a.kv}.onnx"), "NPU")
        if li % 8 == 7:
            print(f"  loaded {li+1}/32  rss={_peak_gb():.2f}GB", flush=True)
    print(f"preload {time.time()-t0:.1f}s", flush=True)

    cos_t, sin_t = rope_table(n_prompt + a.max_new + 1)
    conv = {li: np.zeros((1, 8192, 3), np.float16) for li in LINEAR}
    state = {li: np.zeros((1, 32, 128, 128), np.float32) for li in LINEAR}
    kbuf = {li: np.zeros((1, 16, a.kv, 256), np.float16) for li in FULL}
    vbuf = {li: np.zeros((1, 16, a.kv, 256), np.float16) for li in FULL}
    mask_idx = np.zeros((16, 3), np.int64)
    mask_idx[:, 1] = np.arange(16)
    norm_w = final_norm_weight()
    logits_net = None
    if a.logits_dev:
        lp = os.path.join(DEC, "logits_proj_i8.onnx" if a.logits_int8 else "logits_proj_f16.onnx")
        if os.path.exists(lp):
            logits_net = compile_onnx(lp, a.logits_dev)
            print(f"logits proj on {a.logits_dev}", flush=True)

    def step_token(tid, t):
        h = bf16_embed.rows(np.array([[tid]], np.int64)).astype(np.float16)
        mask = np.full((1, 1, 1, a.kv), NEG, np.float16)
        mask[0, 0, 0, : t + 1] = 0.0
        pos = t
        mask_idx[:, 2] = t
        for li in range(32):
            if li in LINEAR:
                pre, rec, suf = nets[li]
                po = pre([h, conv[li]])
                conv[li] = np.asarray(po[pre.outputs[6]])
                q, k, v, b, g, z = [np.asarray(po[pre.outputs[i]], np.float32) for i in range(6)]
                so = rec([q, k, v, b, g, z, state[li]])
                state[li] = np.asarray(so[rec.outputs[1]])
                y = np.asarray(so[rec.outputs[0]]).reshape(1, 1, 4096)
                h = np.asarray(suf([h, y])[suf.outputs[0]]).astype(np.float16)
            else:
                r = nets[li]({
                    "hidden": h, "past_k": kbuf[li], "past_v": vbuf[li],
                    "cos": cos_t[:, :, pos : pos + 1], "sin": sin_t[:, :, pos : pos + 1],
                    "mask": mask, "pos_idx": mask_idx,
                })
                kbuf[li] = np.asarray(r[nets[li].outputs[1]])
                vbuf[li] = np.asarray(r[nets[li].outputs[2]])
                h = np.asarray(r[nets[li].outputs[0]]).reshape(1, 1, 2560).astype(np.float16)
        return h

    t = 0
    out_ids = []
    t_start = time.perf_counter()
    last = None
    for tid in ids:
        last = step_token(int(tid), t)
        t += 1
    prefill_s = time.perf_counter() - t_start
    print(f"prefill {n_prompt} tokens {prefill_s:.2f}s ({prefill_s/n_prompt*1000:.0f} ms/token)", flush=True)

    t_gen = time.perf_counter()
    t_logit = 0.0
    for _ in range(a.max_new):
        tl0 = time.perf_counter()
        x = last[0, 0].astype(np.float32)
        ms = np.mean(x * x, keepdims=True)
        xn = x / np.sqrt(ms + 1e-6) * norm_w
        if logits_net is not None:
            logits = np.asarray(logits_net([xn.astype(np.float16)[None]])[logits_net.outputs[0]],
                                np.float32).reshape(-1)
        else:
            logits = bf16_embed.logits(xn)
        nid = int(np.argmax(logits)) if a.greedy else int(np.random.choice(len(logits), p=_softmax(logits)))
        t_logit += time.perf_counter() - tl0
        out_ids.append(nid)
        last = step_token(nid, t)
        t += 1
    gen_s = time.perf_counter() - t_gen

    txt = tok.decode(out_ids)
    print("\n--- generated ---")
    print(txt)
    print("--- ids:", out_ids)
    print(f"GEN {a.max_new} tokens {gen_s:.2f}s  {gen_s/a.max_new*1000:.0f} ms/token")
    print(f"  其中 logits 合计 {t_logit:.2f}s ({t_logit/a.max_new*1000:.0f} ms/token)，"
          f"32 层前向 {(gen_s-t_logit)/a.max_new*1000:.0f} ms/token")
    print(f"TOTAL incl logits {time.perf_counter()-t_start:.2f}s")
    print(f"PEAK_RSS {_peak_gb():.2f} GB")

    json.dump({"prompt": a.text, "ids": out_ids, "text": txt,
               "ms_per_token": gen_s / a.max_new * 1000, "prompt_tokens": n_prompt},
              open(os.path.join(DEC, "gen_result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


if __name__ == "__main__":
    main()