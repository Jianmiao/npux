"""原始 checkpoint → 模板 ConstIO 的快速翻译器。

不构造完整 PyTorch 模块（`SC.build` 的模块创建/参数复制在实时路径里占到秒级），
直接把 checkpoint 张量按 SegMap 的条目映射成模块参数名、转成 f16、做必要的
3×3 空间转置，再调用各条目的 pack 重打包进模板 ConstIO。
"""
from __future__ import annotations

import numpy as np
import torch


_RES_MAP = {
    "n1.": "in_layers.0.",
    "c1.": "in_layers.2.",
    "emb.": "emb_layers.1.",
    "n2.": "out_layers.0.",
    "c2.": "out_layers.3.",
    "skip.": "skip_connection.",
}


def _res_key(name: str) -> str:
    i = name.find(".")
    return _RES_MAP[name[:i + 1]] + name[i + 1:]


def _tr_key(name: str) -> str:
    if name.startswith("norm."):
        return "norm." + name[5:]
    if name.startswith("pin."):
        return "proj_in." + name[4:]
    if name.startswith("pout."):
        return "proj_out." + name[5:]
    if name.startswith("blocks."):
        rest = name[len("blocks."):]
        dot = rest.find(".")
        idx = rest[:dot]
        sub = rest[dot + 1:]
        if sub.startswith(("n1.", "n2.", "n3.")):
            sub = "norm" + sub[1:]
        elif sub.startswith(("a1.", "a2.")):
            att = "attn1." if sub.startswith("a1.") else "attn2."
            tail = sub[3:]
            if tail.startswith("q."):
                tail = "to_q." + tail[2:]
            elif tail.startswith("k."):
                tail = "to_k." + tail[2:]
            elif tail.startswith("v."):
                tail = "to_v." + tail[2:]
            elif tail.startswith("o."):
                tail = "to_out.0." + tail[2:]
            sub = att + tail
        elif sub.startswith("proj."):
            sub = "ff.net.0.proj." + sub[5:]
        elif sub.startswith("ff."):
            sub = "ff.net.2." + sub[3:]
        return "transformer_blocks.%s.%s" % (idx, sub)
    raise KeyError("unknown tr param: %s" % name)


def param_to_ckpt_key(seg, name: str) -> str:
    """SegMap 里的模块参数名 → checkpoint 完整键名。"""
    _segname, kind, pre, _ci, _lvl, _co, _in, _emit, _xch = seg
    if kind in ("conv_in", "down"):
        return pre + name
    if kind == "res":
        return pre + _res_key(name)
    if kind == "tr":
        return pre + _tr_key(name)
    if kind == "mid":
        if name.startswith("res0."):
            return pre + "0." + _res_key(name[5:])
        if name.startswith("tr."):
            return pre + "1." + _tr_key(name[3:])
        if name.startswith("res1."):
            return pre + "2." + _res_key(name[5:])
    if kind == "up":
        if name.startswith("res."):
            return pre + "0." + _res_key(name[4:])
        if name.startswith("tr."):
            return pre + "1." + _tr_key(name[3:])
        if name.startswith("up.conv."):
            return pre + "2.conv." + name[len("up.conv."):]
    if kind == "out":
        if name.startswith("gn."):
            return pre + "0." + name[3:]
        if name.startswith("conv."):
            return pre + "2." + name[5:]
    raise KeyError("unknown %s param: %s" % (kind, name))


def _tensor_to_np(t: torch.Tensor, transpose: bool, lora=None, stem: str | None = None) -> np.ndarray:
    if lora is not None and stem is not None and lora.has(stem):
        d = lora.delta(stem, tuple(t.shape))
        t = (t.float() + d).to(torch.float16)
    elif t.dtype != torch.float16:
        t = t.to(torch.float16)
    w = t.detach().cpu().numpy()
    if transpose and w.ndim == 4 and tuple(w.shape[2:]) == (3, 3):
        w = np.ascontiguousarray(w.transpose(0, 1, 3, 2))
    return w


def fast_repack_constio(ci0: bytes, sm, f, seg, transpose: bool = False,
                        lora=None, prefix: str = "model.diffusion_model.") -> bytes:
    """直接从已打开的 safetensors 句柄重打包 ConstIO，不构造模块/不保留 P 字典。"""
    buf = bytearray(ci0)
    fast_repack_constio_into(buf, 0, len(buf), sm, f, seg, transpose, lora=lora, prefix=prefix)
    return bytes(buf)


def fast_repack_constio_into(dst_buf: bytearray, off: int, size: int,
                             sm, f, seg, transpose: bool = False,
                             lora=None, prefix: str = "model.diffusion_model.") -> None:
    """把重打包后的 ConstIO 直接写进 dst_buf[off:off+size]，零整段拷贝。"""
    mv = memoryview(dst_buf)[off:off + size]
    arr = np.frombuffer(mv, dtype="<f2")
    for name, e in sm.items.items():
        key = param_to_ckpt_key(seg, name)
        stem = None
        if lora is not None and key.endswith(".weight"):
            stem = key[len(prefix):-len(".weight")] if key.startswith(prefix) else key[:-len(".weight")]
        w = _tensor_to_np(f.get_tensor(key), transpose, lora, stem)
        if e.kind in ("bias", "phasevec"):
            e.pack(mv, w)
        else:
            e.pack(arr, w)