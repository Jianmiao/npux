"""模型前端：把外部格式翻译成 npux.ir.Graph。

S1 先做 ONNX（onnx 库解析 protobuf，不依赖 onnxruntime）。
"""


class Frontend:
    name = "base"

    def can_load(self, path: str) -> bool:
        raise NotImplementedError

    def load(self, path: str):
        raise NotImplementedError


__all__ = ["Frontend", "OnnxFrontend", "summarize"]


def __getattr__(name):
    # ONNX 前端依赖 onnx 包；torch.export 前端等新入口不该被它拖累，
    # 只有真正访问 OnnxFrontend / summarize 时才导入。
    if name in ("OnnxFrontend", "summarize"):
        from . import onnx_frontend

        return getattr(onnx_frontend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
