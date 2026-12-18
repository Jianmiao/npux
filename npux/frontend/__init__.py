"""模型前端：把外部格式翻译成 npux.ir.Graph。

当前入口：
- ``npux.frontend.builders``：原生 safetensors / pth / gguf 权重 + config 构图；
- ``npux.frontend.torch_export``：PyTorch ``torch.export`` 抓 ATen 图，切分 NPU 子图。
"""


class Frontend:
    name = "base"

    def can_load(self, path: str) -> bool:
        raise NotImplementedError

    def load(self, path: str):
        raise NotImplementedError


__all__ = ["Frontend"]