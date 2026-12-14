"""conv1d 的精确行置换：GGUF 第 i 行 ↔ HF 第 p[i] 行。

按 4 个 float 的字节做哈希精确匹配，不看最近邻；同时检查 p 是否双射、是否只在
128 行块级别置换、是否行内也有位移。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from npuforge.formats import gguf_fmt, safetensors_fmt  # noqa: E402

HF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf"
GG = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
P = "model.language_model.layers."


def row_perm(layer):
    idx = json.load(open(os.path.join(HF, "model.safetensors.index.json")))
    k = f"{P}{layer}.linear_attn.conv1d.weight"
    hf = safetensors_fmt.load(os.path.join(HF, idx["weight_map"][k]), dtype="float16")[k]
    hf = np.ascontiguousarray(hf.astype(np.float32).reshape(-1, 4))
    g = gguf_fmt.GGUFFile(GG)
    gc = np.ascontiguousarray(
        np.asarray(g.tensor(f"blk.{layer}.ssm_conv1d.weight"), dtype=np.float32).reshape(-1, 4))

    seen = {}
    for i, r in enumerate(hf):
        seen.setdefault(r.tobytes(), []).append(i)
    dup = sum(1 for v in seen.values() if len(v) > 1)
    p, miss = [], 0
    for r in gc:
        hit = seen.get(r.tobytes())
        if not hit:
            miss += 1
            p.append(-1)
        else:
            p.append(hit[0] if len(hit) == 1 else hit.pop(0))
    return p, dup, miss, len(hf), len(gc)


def report(p, dup, miss, n_hf, n_gc):
    print(f"HF 行 {n_hf}  GGUF 行 {n_gc}  重复行组 {dup}  未匹配行 {miss}")
    if miss:
        print("存在未匹配行，说明不是纯置换（可能有量化重排或数值改动）")
    ok = sorted(p) == list(range(n_hf))
    print(f"p 是否双射: {ok}")
    # 块级结构
    B = 128
    blocks = [p[i] // B for i in range(0, min(len(p), n_hf), B)]
    same_in_block = all(p[i] % B == i % B for i in range(min(len(p), n_hf)) if p[i] >= 0)
    print(f"块内偏移保持一致: {same_in_block}")
    print(f"块映射（共 {len(blocks)} 块）: {blocks}")
    # 找出所有 p[i] != i 的区间
    runs, cur = [], None
    for i in range(len(p)):
        if p[i] != i:
            if cur is None:
                cur = [i, i]
            else:
                cur[1] = i
        else:
            if cur is not None:
                runs.append(tuple(cur))
                cur = None
    if cur:
        runs.append(tuple(cur))
    print(f"错位区间（行号）: {runs[:10]}{' …' if len(runs) > 10 else ''}")


def main():
    for layer in (int(x) for x in (sys.argv[1:] or ["0"])):
        p, dup, miss, n_hf, n_gc = row_perm(layer)
        print(f"=== L{layer} ===")
        report(p, dup, miss, n_hf, n_gc)
        np.save(os.path.join(os.path.dirname(__file__), "artifacts", f"conv_perm_L{layer}.npy"),
                np.array(p, dtype=np.int32))
        print()


if __name__ == "__main__":
    main()