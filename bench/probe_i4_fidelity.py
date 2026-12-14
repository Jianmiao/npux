"""int4 / int8 / f16 三档的端到端保真度：同一 prompt，比最后一层 logits 的 cos 与 top-5。

    python bench/probe_i4_fidelity.py --prompt 你好，介绍一下你自己
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import npuforge.nf_load as nf  # noqa: E402

NEG = -65504.0
MODEL = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"


def last_logits(graphs, prompt, n_tokens):
    """跑 n_tokens 步，返回最后位置的 logits（f32）。"""
    if True:
        h = nf.load(MODEL, int8=False, graphs_dir=graphs, verbose=True)
        print("  实际图集:", h._gdir)
        be = __import__("npuforge.decoders.qwen35", fromlist=["embed"]).embed
        be.set_model(MODEL)
        norm_w = nf._final_norm_weight(MODEL)
        ids = h._tok(prompt).input_ids
        cos_t, sin_t = nf._rope_table(len(ids) + 2)
        conv = {li: np.zeros((1, 8192, 3), np.float16) for li in nf.LINEAR}
        state = {li: np.zeros((1, 32, 128, 128), np.float32) for li in nf.LINEAR}
        kbuf = {li: np.zeros((1, 16, h.kv, 256), np.float16) for li in nf.FULL}
        vbuf = {li: np.zeros((1, 16, h.kv, 256), np.float16) for li in nf.FULL}
        idx = np.zeros((16, 3), np.int64)
        idx[:, 1] = np.arange(16)
        nets = h._nets
        x = None
        for t, tid in enumerate(ids[:n_tokens]):
            x = be.rows(np.array([[tid]], np.int64)).astype(np.float16)
            mask = np.full((1, 1, 1, h.kv), NEG, np.float16)
            mask[0, 0, 0, : t + 1] = 0.0
            idx[:, 2] = t
            for li in range(32):
                if li in nf.LINEAR:
                    pre, rec, suf = nets[li]
                    po = pre([x, conv[li]])
                    conv[li] = np.asarray(po[pre.outputs[6]])
                    q, k, v, b, g, z = [np.asarray(po[pre.outputs[i]], np.float32) for i in range(6)]
                    so = rec([q, k, v, b, g, z, state[li]])
                    state[li] = np.asarray(so[rec.outputs[1]])
                    y = np.asarray(so[rec.outputs[0]]).reshape(1, 1, 4096)
                    x = np.asarray(suf([x, y])[suf.outputs[0]]).astype(np.float16)
                else:
                    r = nets[li]({"hidden": x, "past_k": kbuf[li], "past_v": vbuf[li],
                                  "cos": cos_t[:, :, t:t + 1], "sin": sin_t[:, :, t:t + 1],
                                  "mask": mask, "pos_idx": idx})
                    kbuf[li] = np.asarray(r[nets[li].outputs[1]])
                    vbuf[li] = np.asarray(r[nets[li].outputs[2]])
                    x = np.asarray(r[nets[li].outputs[0]]).reshape(1, 1, 2560).astype(np.float16)
        v = x[0, 0].astype(np.float32)
        ms = np.mean(v * v, keepdims=True)
        xn = v / np.sqrt(ms + 1e-6) * norm_w
        if getattr(h, "_logits_net", None) is not None:
            lg = np.asarray(h._logits_net([xn.astype(np.float16)[None]])[h._logits_net.outputs[0]],
                            np.float32).reshape(-1)
        else:
            lg = be.logits(xn)
        h.close()
        return lg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="你好，介绍一下你自己")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    sets = {
        "f16 ": r"E:\Intel NPU推理后端自建\gguf_decode",
        "int4": r"E:\Intel NPU推理后端自建\gguf_int4",
    }
    out = {}
    for name, p in sets.items():
        print(f"--- {name.strip()} ---")
        out[name] = last_logits(p, a.prompt, a.n)
    ref = out["f16 "]
    for name, lg in out.items():
        cos = float(lg @ ref / (np.linalg.norm(lg) * np.linalg.norm(ref)))
        t5 = np.argsort(-lg)[:5]
        r5 = np.argsort(-ref)[:5]
        print(f"{name}: cos={cos:.6f}  top5 重合 {len(set(t5) & set(r5))}/5  "
              f"argmax {'同' if t5[0] == r5[0] else '不同'} ({t5[0]} vs {r5[0]})")


if __name__ == "__main__":
    main()