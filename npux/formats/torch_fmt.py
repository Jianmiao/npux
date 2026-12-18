"""pth / pt / TorchScript 读取。

pth 有两类：
  1. 纯 state_dict —— 只有权重，不含连接关系，必须靠 config.json + 构造器建图
  2. checkpoint —— 外面套一层 {"state_dict": ...} / {"model": ...} / Lightning 的 {"state_dict": ...}

TorchScript(.pt traced) 自带图，但导出成我们的 IR 需要额外工作，这里只做提示，
不静默降级成"当权重用"。
"""

import numpy as np


def _unwrap(obj):
    """把 checkpoint 外壳剥掉，取出真正的 state_dict。"""
    if not isinstance(obj, dict):
        return obj
    for key in ("state_dict", "model_state_dict", "model", "module", "net"):
        inner = obj.get(key)
        if isinstance(inner, dict) and inner and all(hasattr(v, "shape") for v in inner.values()):
            return inner
    return obj


def load(path: str, dtype: str = "float32") -> dict:
    """读成 {name: np.ndarray}。记录原 dtype 到 __meta__ 里（不塞进张量表）。"""
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(obj, torch.jit.ScriptModule) or isinstance(obj, torch.jit.RecursiveScriptModule):
        raise ValueError(
            f"{path} 是 TorchScript（自带计算图），不是 state_dict。"
            "本前端不做 TorchScript 图翻译，请用 torch.export 前端（npux.torch）接入，或用 pth state_dict + config.json。")

    sd = _unwrap(obj)
    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"{path} 里没有可用的 state_dict")

    out = {}
    for name, t in sd.items():
        if not hasattr(t, "detach"):
            continue
        arr = t.detach().cpu()
        if arr.is_complex():
            raise ValueError(f"张量 {name} 是复数，NPU 不支持")
        if arr.dtype == torch.bfloat16:
            arr = arr.float()
        arr = arr.numpy()
        if dtype == "float32" and arr.dtype in (np.float16, np.float64):
            arr = arr.astype(np.float32)
        out[name] = arr
    if not out:
        raise ValueError(f"{path} 的 state_dict 里没有张量")
    return out


def save(path: str, tensors: dict) -> int:
    import os

    import torch

    sd = {}
    for k, v in tensors.items():
        a = np.asarray(v)
        # 与 safetensors 同理：ascontiguousarray 会把 0 维升成 1 维
        sd[k] = torch.from_numpy(a) if a.ndim == 0 else torch.from_numpy(np.ascontiguousarray(a))
    torch.save(sd, path)
    return os.path.getsize(path)
