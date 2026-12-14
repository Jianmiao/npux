"""GGUF 权重注入验针：同一张图，HF 权重 vs Q4_K_M 权重，同随机输入对拍。

判据：映射对了 cos 应该在 0.99 量级（只差量化误差）；映射错了（比如漏转置）会掉到 0.x 甚至负数。
"""

import argparse
import os

import numpy as np
import openvino as ov

from npuforge.formats import gguf_fmt
from npuforge import gguf_weights

DEC = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"
OUT = os.path.join(DEC, "gguf")


GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run(cm, seed=0):
    rng = np.random.default_rng(seed)
    feed = {}
    for i in cm.inputs:
        shape = list(i.shape)
        feed[i] = rng.standard_normal(shape).astype(np.float16)
    return np.asarray(cm(feed)[cm.outputs[0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=GGUF)
    ap.add_argument("--layers", default="0,3")
    a = ap.parse_args()

    g = gguf_fmt.GGUFFile(a.gguf)
    core = ov.Core()
    os.makedirs(OUT, exist_ok=True)
    layers = [int(x) for x in a.layers.split(",")]

    plan = []
    for li in layers:
        if li in (3, 7, 11, 15, 19, 23, 27, 31):
            plan.append((f"dec_full_L{li}_kv32.onnx", li, "full"))
        else:
            plan += [(f"dec_prefix_L{li}.onnx", li, "prefix"),
                     (f"recur_step_L{li}.onnx", li, "recur"),
                     (f"dec_suffix_L{li}.onnx", li, "suffix")]

    for fname, li, fam in plan:
        src = os.path.join(DEC, fname)
        dst = os.path.join(OUT, fname)
        done = gguf_weights.patch(src, dst, g, li, fam)
        cm_ref = core.compile_model(core.read_model(src), "NPU")
        cm_new = core.compile_model(core.read_model(dst), "NPU")
        fr = run(cm_ref)
        fn = run(cm_new)
        c = cos(fr, fn)
        rel = float(np.linalg.norm(fr.astype(np.float64) - fn.astype(np.float64)) /
                    (np.linalg.norm(fr.astype(np.float64)) + 1e-12))
        print(f"{fname:24s} 权重 {len(done):2d} 个  cos={c:.6f}  relL2={rel:.4f}")
        for nm, key, want in done:
            print(f"     {nm:34s} <- blk.{li}.{key:26s} {want}")


if __name__ == "__main__":
    main()