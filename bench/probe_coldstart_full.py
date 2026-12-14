"""冷启动验收：整模型 80 张图全编一遍，量墙钟与峰值内存，blob 全在内存。

用法：python bench\\probe_coldstart_full.py [workers] [dtype]
"""
import sys
import time

import psutil

from npuforge.coldstart import compile_all

GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
TPL = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    dtype = sys.argv[2] if len(sys.argv) > 2 else "float32"

    proc = psutil.Process()
    peak = [proc.memory_info().rss]

    t0 = time.time()
    blobs, rep = compile_all(GGUF, TPL, dtype=dtype, workers=workers)
    cur = proc.memory_info().rss
    peak.append(cur)

    print()
    print(f"dtype={dtype}  workers={workers}  图 {rep['graphs']} 张")
    print(f"墙钟 {rep['wall']:.1f}s   成功 {len(blobs)}   失败 {len(rep['failed'])}")
    print(f"blob 合计 {rep['blob_bytes'] / 2**30:.2f} GB（全部在内存）")
    print(f"主进程 RSS {cur / 2**20:.0f} MB")
    if rep["per_graph"]:
        tb = sum(v[0] for v in rep["per_graph"].values()) / len(rep["per_graph"])
        tc = sum(v[1] for v in rep["per_graph"].values()) / len(rep["per_graph"])
        print(f"单张平均：建图 {tb:.2f}s  编译 {tc:.2f}s")
    for nm, err in rep["failed"][:5]:
        print(f"  失败 {nm}: {err}")

    # 抽样验证 blob 真能加载
    from npuforge import zero

    rt = zero.Runtime()
    k = "dec_prefix_L0"
    if k in blobs:
        g = rt.load(blobs[k])
        print(f"抽查 {k} 加载 ok，输入 {len(g.inputs) if hasattr(g, 'inputs') else '?'} 个")


if __name__ == "__main__":
    main()