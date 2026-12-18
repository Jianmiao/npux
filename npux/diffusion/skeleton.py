"""稀疏模板 skeleton 缓存的运行时读取器。"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np


class SkeletonStore:
    def __init__(self, dir_path):
        self.dir = dir_path
        with open(os.path.join(dir_path, "index.json"), "r", encoding="utf-8") as f:
            self.index = json.load(f)

    def build_buffer(self, name):
        """返回零初始化后的完整 blob bytearray 骨架（可直接交给 fast_repack）。"""
        m = self.index[name]
        buf = bytearray(m["blob_size"])
        with open(os.path.join(self.dir, name + ".hdr.z"), "rb") as f:
            hdr = zlib.decompress(f.read())
        buf[:len(hdr)] = hdr
        if m.get("tail_size"):
            with open(os.path.join(self.dir, name + ".tail.z"), "rb") as f:
                tail = zlib.decompress(f.read())
            pos = m["off"] + m["ci_size"]
            buf[pos:pos + len(tail)] = tail
        with np.load(os.path.join(self.dir, name + ".resid.npz")) as z:
            idx = z["idx"].astype(np.uint32, copy=False)
            val = z["val"]
            view = np.frombuffer(buf, dtype=np.uint8)
            view[m["off"] + idx] = val
        return buf