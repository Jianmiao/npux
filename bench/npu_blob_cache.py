"""NPU blob 磁盘缓存：同一张静态 ONNX 只编译一次，后续直接装 blob。

只针对已静态化的 ONNX（Qwen3.5 分层产物）。不改变 npuforge 的默认行为。
"""
import os

import numpy as np


def _io_prec(t):
    dt = str(t.dtype).lower()
    if dt in ("int32", "int64"):
        return "i32"
    if dt in ("uint8", "int8", "bool", "float16"):
        return {"uint8": "u8", "int8": "i8", "bool": "boolean",
                "float16": "f16"}[dt]
    return "f32"


class BlobCache:
    def __init__(self, root: str):
        from npuforge.backends.npu import NpuBackend

        self.root = root
        os.makedirs(root, exist_ok=True)
        self.be = NpuBackend()
        if not self.be.available():
            raise RuntimeError(f"NPU 不可用：{self.be._err}")

    def path(self, onnx_path: str, tag: str) -> str:
        return os.path.join(self.root, tag + ".blob")

    def load(self, onnx_path: str, tag: str, dtype: str = "float32"):
        """返回 (NpuCompiled, 是否命中缓存)。"""
        from npuforge.backends.npu import NpuCompiled
        from npuforge.frontend.ir_export import export_ir
        from npuforge.frontend.onnx_frontend import OnnxFrontend
        from npuforge import vcl

        bp = self.path(onnx_path, tag)
        if os.path.exists(bp):
            blob = open(bp, "rb").read()
            g = self.be.runtime.load(blob)
            return NpuCompiled(g, self.be.runtime, meta={"blob_bytes": len(blob),
                                                         "cached": True}), True

        g = OnnxFrontend().load(onnx_path)
        xml, wbin = export_ir(g, weight_dtype="float16" if dtype == "float16" else "float32")
        ins = [vcl.TensorSpec(i, _io_prec(t), len(t.shape)) for i, t in enumerate(g.inputs)]
        outs = [vcl.TensorSpec(i, _io_prec(t), len(t.shape)) for i, t in enumerate(g.outputs)]
        blob = self.be.compiler.compile(xml, wbin, ins, outs)
        with open(bp, "wb") as f:
            f.write(blob)
        graph = self.be.runtime.load(blob)
        return NpuCompiled(graph, self.be.runtime,
                           meta={"blob_bytes": len(blob), "cached": False},
                           port_names=([t.name for t in g.inputs],
                                       [t.name for t in g.outputs])), False
