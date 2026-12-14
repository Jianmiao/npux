"""GGUF 权重注入探针：先把 GGUF 张量名与 decode 图 initializer 的映射关系摸清楚。

只做两件事：
1. 统计 GGUF 里的张量命名模式（去掉 blk.N）与形状；
2. 读一个大张量反量化，确认 gguf_fmt 的 k-quant 路径可用。
"""

import argparse
import collections
import os
import re

import numpy as np

from npuforge.formats import gguf_fmt

BLK = re.compile(r"blk\.\d+\.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf")
    ap.add_argument("--graph", default=r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode\dec_prefix_L0.onnx")
    a = ap.parse_args()

    f = gguf_fmt.GGUFFile(a.gguf)
    names = list(f.tensors.keys())
    print(f"gguf: {os.path.basename(a.gguf)}  tensors={len(names)}")
    print("type id 分布:", dict(collections.Counter(v["type"] for v in f.tensors.values())))

    pat = collections.Counter(BLK.sub("blk.N.", n) for n in names)
    print("\n命名模式（形状取自第一个实例）：")
    for k in sorted(pat):
        first = next(n for n in names if BLK.sub("blk.N.", n) == k)
        print(f"  {k:36s} x{pat[k]:<3d} {f.tensors[first]['shape']}")

    print("\n反量化抽样：")
    for n in ("blk.0.attn_qkv.weight", "blk.3.attn_q.weight"):
        if n not in f.tensors:
            print(f"  {n}: 不在文件里")
            continue
        w = np.asarray(f.tensor(n), dtype=np.float32)
        print(f"  {n:28s} {w.shape} absmean={np.abs(w).mean():.5f} "
              f"min={w.min():.4f} max={w.max():.4f}")

    if a.graph and os.path.exists(a.graph):
        import onnx

        m = onnx.load(a.graph, load_external_data=False)
        print(f"\n{os.path.basename(a.graph)} initializers:")
        for i in m.graph.initializer:
            print(f"  {i.name:12s} {list(i.dims)}")


if __name__ == "__main__":
    main()