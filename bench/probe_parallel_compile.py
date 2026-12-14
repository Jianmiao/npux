"""量一下 NPU 编译能不能并行：81 张图彼此独立，若线性 122 s 能压到 20 s 量级，
冷启动就从"等整本翻完"变成"几秒钟开播"。

串行 N 张 vs 并行 N 张，同一批图、同样设备，只计 compile 时间（不落 blob）。
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import openvino as ov

D = r"E:\Intel NPU推理后端自建\gguf_decode"


def pick(n):
    names = sorted(f for f in os.listdir(D) if f.endswith(".onnx"))[:n]
    return [os.path.join(D, f) for f in names]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    files = pick(n)
    core = ov.Core()
    print(f"设备 {core.available_devices}", flush=True)

    t0 = time.time()
    for p in files:
        core.compile_model(p, "NPU")
    serial = time.time() - t0
    print(f"串行 {n} 张 {serial:.1f}s  ({serial / n:.2f}s/张)", flush=True)

    for workers in (4, 8):
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(lambda p: core.compile_model(p, "NPU"), files))
        par = time.time() - t0
        print(f"并行 {workers} 路 {n} 张 {par:.1f}s  加速 {serial / par:.2f}x", flush=True)


if __name__ == "__main__":
    main()