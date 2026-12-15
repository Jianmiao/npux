"""模型格式层：safetensors / pth / gguf 的读写与反量化。

统一约定：读出来的都是 {tensor_name: np.ndarray}，纯权重容器。
建图靠 config.json + npuforge.frontend.builders 里的架构构造器。
"""

from . import gguf_fmt, safetensors_fmt, torch_fmt

__all__ = ["safetensors_fmt", "torch_fmt", "gguf_fmt"]
