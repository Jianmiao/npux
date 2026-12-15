"""架构构造器：config.json + state_dict -> NPGraph。

state_dict 是纯权重容器，不含连接关系；连接关系只能由这里的构造器按架构给出。
只支持 bert / llama / qwen2 三类，未知架构由 loader 明确报错，不静默降级。

三种输入的取用方式：
  safetensors / pth : config.json 提供超参，构造器建图
  gguf             : general.architecture + <arch>.* 超参，构造器建图
  onnx             : 图本身自带连接关系，不走构造器
"""

from . import bert, common, llama

ARCH_BUILDERS = {
    "bert": bert.build,
    "llama": llama.build_llama,
    "qwen2": llama.build_qwen2,
}

__all__ = ["bert", "llama", "common", "ARCH_BUILDERS", "build"]
