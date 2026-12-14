"""冷启动到可跑的端到端计时：并行编 80 张 → 全部灌进 zero 运行时 → 跑一发验证。

用法：python bench\\probe_coldstart_session.py [workers] [dtype]
"""
import sys
import time

import numpy as np
import psutil

from npuforge.coldstart import load_session

GGUF = r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
TPL = r"C:\Users\21294\DoubaoWork\chats\2026-12-14\new-chat-18\npuforge_decode"


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    dtype = sys.argv[2] if len(sys.argv) > 2 else "float32"

    proc = psutil.Process()
    t0 = time.time()
    s = load_session(GGUF, TPL, dtype=dtype, workers=workers)
    total = time.time() - t0

    print()
    print(f"{s!r}")
    print(f"从零到可跑：{total:.1f}s（其中装载 {s.load_s:.1f}s）")
    print(f"主进程 RSS {proc.memory_info().rss / 2**20:.0f} MB")

    # 真跑一发：prefix_L0 两个输入
    name = "dec_prefix_L0"
    g = s.nets[name]
    rng = np.random.default_rng(0)
    feeds = {}
    for t in g.inputs:
        if "conv" in t.name.lower():
            feeds[t.name] = np.zeros((1, 8192, 3), np.float16)
        else:
            feeds[t.name] = (rng.standard_normal((1, 1, 2560)) * 0.02).astype(np.float16)
    t0 = time.time()
    out = g.run(feeds)
    print(f"{name} 跑通 {(time.time()-t0)*1000:.0f} ms，输出 {len(out)} 个")


if __name__ == "__main__":
    main()