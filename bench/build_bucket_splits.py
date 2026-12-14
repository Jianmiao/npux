"""为 seq=16/32 桶构建线性层的三段切分 ONNX。"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_linear_recurrence import build_split

# Qwen3.5 4B 的线性层位置
LINEAR = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30]

t0 = time.time()
for seq in (16, 32):
    for li in LINEAR:
        pp, cp, sp = build_split(li, seq=seq, force=True)
        print(f"seq{seq} L{li} ok {time.time()-t0:.1f}s", flush=True)
print("done", time.time() - t0, flush=True)
