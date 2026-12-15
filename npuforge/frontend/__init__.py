"""模型前端：把外部格式翻译成 npuforge.ir.Graph。

S1 先做 ONNX（onnx 库解析 protobuf，不依赖 onnxruntime）。
"""


class Frontend:
    name = "base"

    def can_load(self, path: str) -> bool:
        raise NotImplementedError

    def load(self, path: str):
        raise NotImplementedError


from .onnx_frontend import OnnxFrontend, summarize  # noqa: E402

__all__ = ["Frontend", "OnnxFrontend", "summarize"]
