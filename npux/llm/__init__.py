"""LLM 增量解码：KV cache + 静态桶 + prefill/decode 流水线（S6）。

Meteor Lake 的 NPU 不支持动态 shape，cache 长度只能落在固定桶上。所以 decode 图按
`past_len = 桶大小` 编译一次，实际历史不足一桶时后端补零、靠 mask 屏蔽掉。换桶要重编译
（`stats["recompiles"]` 记这笔账）。

为什么 K/V 由 Python 侧拼而不是图里写：NPU 没有 ScatterND，图内没法把新 K/V 原地写进
cache 的第 pos 个位置。所以图只输出「这一步的新 K/V」（已过 RoPE、未做 GQA 展开），
由这里 `cache[:, :, pos] = new_k` 落盘。多一次 numpy 拷贝，但不引入任何 NPU 不认的算子。

RoPE 位置也不能烘成常量（每步都不同），所以 decode 图的 cos/sin 是**图输入**。这一点顺带
避开了「用运行时 int 索引 Gather 位置表」——整型图输入会让导出器解析不出静态形状。
"""

import numpy as np

from ..frontend.builders import llama as _llama
from ..frontend.builders import common as C


def rope_row(pos: int, head_dim: int, theta: float = 10000.0):
    """单个位置的 cos/sin，形状 (1,1,1,head_dim)。与 common.rope_tables 同源。"""
    half = head_dim // 2
    inv = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) / half))
    ang = float(pos) * inv
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    c2 = np.concatenate([c, c]).reshape(1, 1, 1, head_dim)
    s2 = np.concatenate([s, s]).reshape(1, 1, 1, head_dim)
    return c2, s2


class KVCache:
    """每层一份 (batch, kv_heads, cap, head_dim)。"""

    def __init__(self, layers, batch, kv_heads, cap, head_dim, dtype=np.float32):
        self.k = [np.zeros((batch, kv_heads, cap, head_dim), dtype) for _ in range(layers)]
        self.v = [np.zeros((batch, kv_heads, cap, head_dim), dtype) for _ in range(layers)]
        self.cap = cap
        self.pos = 0

    def grow(self, new_cap):
        """换更大的桶：开新 buffer 并拷过去。"""
        for arr in (self.k, self.v):
            for i, a in enumerate(arr):
                b = np.zeros((a.shape[0], a.shape[1], new_cap, a.shape[3]), a.dtype)
                b[:, :, :self.pos] = a[:, :, :self.pos]
                arr[i] = b
        self.cap = new_cap

    def tensor_dict(self) -> dict:
        """显式张量接口：``past_k.<L>`` / ``past_v.<L>`` → (B,kv,cap,hd) 数组视图。"""
        out = {}
        for i in range(len(self.k)):
            out[f"past_k.{i}"] = self.k[i]
            out[f"past_v.{i}"] = self.v[i]
        return out

    @classmethod
    def from_tensor_dict(cls, tensors: dict, *, layers: int, batch: int, kv_heads: int,
                         head_dim: int, pos: int, dtype=np.float32) -> "KVCache":
        """从显式张量恢复 cache；缺失层报错，超过 pos 的位置留空。"""
        if pos < 0:
            raise ValueError(f"pos 不能为负：{pos}")
        first = None
        for i in range(layers):
            for p in ("past_k.", "past_v."):
                key = f"{p}{i}"
                if key not in tensors:
                    raise KeyError(f"KV cache 张量缺少 {key!r}")
            first = np.asarray(tensors[f"past_k.{i}"])
        if first is None:
            raise ValueError("layers 必须大于 0")
        if first.ndim != 4 or tuple(first.shape[:2]) != (batch, kv_heads) or int(first.shape[3]) != head_dim:
            raise ValueError(
                f"past_k.0 形状应为 ({batch}, {kv_heads}, cap, {head_dim})，收到 {first.shape}"
            )
        cap = int(first.shape[2])
        if pos > cap:
            raise ValueError(f"pos={pos} 大于 cache 容量 {cap}")
        cache = cls(layers, batch, kv_heads, cap, head_dim, dtype=dtype)
        for i in range(layers):
            k = np.asarray(tensors[f"past_k.{i}"])
            v = np.asarray(tensors[f"past_v.{i}"])
            if tuple(k.shape) != (batch, kv_heads, cap, head_dim) or tuple(v.shape) != tuple(k.shape):
                raise ValueError(f"第 {i} 层 KV 张量形状不一致：{k.shape}/{v.shape}")
            cache.k[i] = np.ascontiguousarray(k, dtype=dtype).copy()
            cache.v[i] = np.ascontiguousarray(v, dtype=dtype).copy()
        cache.pos = int(pos)
        return cache


class LLMEngine:
    """prefill 一次吃完整 prompt，之后每步 decode 一个 token。"""

    def __init__(self, cfg: dict, sd: dict, backend, batch: int = 1,
                 buckets=(16, 32, 64, 128), with_qkv_bias: bool = False, name: str = "llm"):
        c = _llama._cfg(cfg)
        if c["hidden"] % c["heads"]:
            raise ValueError("hidden 必须能被 heads 整除")
        self.cfg, self.sd, self.backend = c, sd, backend
        self.batch, self.name = batch, name
        self.with_qkv_bias = with_qkv_bias
        self.buckets = sorted(int(b) for b in buckets)
        self.hd = c["hidden"] // c["heads"]
        self.kv_heads = c["kv_heads"]
        self.layers = c["layers"]
        self.cache = None
        self._prefill = {}
        self._decode = {}
        self.stats = {"prefills": 0, "decodes": 0, "recompiles": 0}

    # ---------- 图 ----------
    def _prefill_graph(self, seq):
        if seq not in self._prefill:
            g = _llama.build(self.cfg, self.sd, batch=self.batch, seq=seq,
                             name=f"{self.name}/prefill{seq}",
                             with_qkv_bias=self.with_qkv_bias, emit_kv=True)
            self._prefill[seq] = self.backend.compile(g)
            self.stats["recompiles"] += 1
        return self._prefill[seq]

    def _decode_graph(self, bucket):
        if bucket not in self._decode:
            g = _llama.build(self.cfg, self.sd, batch=self.batch, seq=1,
                             name=f"{self.name}/decode{bucket}",
                             with_qkv_bias=self.with_qkv_bias, past_len=bucket,
                             emit_kv=True)
            self._decode[bucket] = self.backend.compile(g)
            self.stats["recompiles"] += 1
        return self._decode[bucket]

    # ---------- 执行 ----------
    def reset(self):
        self.cache = None

    def prefill(self, hidden: np.ndarray) -> np.ndarray:
        """hidden: (batch, seq, hidden) → 同形状输出，并把 KV 灌进 cache。"""
        hidden = np.ascontiguousarray(hidden, np.float32)
        seq = hidden.shape[1]
        cap = next((b for b in self.buckets if b >= seq), None)
        if cap is None:
            cap = seq
        cg = self._prefill_graph(seq)
        out = cg.run({"hidden": hidden})

        self.cache = KVCache(self.layers, self.batch, self.kv_heads, cap, self.hd)
        for L in range(self.layers):
            self.cache.k[L][:, :, :seq] = out[f"new_k.{L}"]
            self.cache.v[L][:, :, :seq] = out[f"new_v.{L}"]
        self.cache.pos = seq
        self.stats["prefills"] += 1
        return out["hidden_out"]

    def decode(self, hidden: np.ndarray) -> np.ndarray:
        """hidden: (batch, 1, hidden) → 同形状输出，cache 前进一步。"""
        if self.cache is None:
            raise RuntimeError("先调 prefill")
        hidden = np.ascontiguousarray(hidden, np.float32)
        pos = self.cache.pos
        bucket = next((b for b in self.buckets if b > pos), pos + 1)
        if bucket != self.cache.cap:
            self.cache.grow(bucket)
        cg = self._decode_graph(bucket)

        cos, sin = rope_row(pos, self.hd, self.cfg["theta"])
        mask = np.zeros((1, 1, 1, bucket + 1), np.float32)
        mask[0, 0, 0, pos:bucket] = -1e9

        feeds = {"hidden": hidden, "rope_cos": cos, "rope_sin": sin, "attn_mask": mask}
        for L in range(self.layers):
            feeds[f"past_k.{L}"] = self.cache.k[L]
            feeds[f"past_v.{L}"] = self.cache.v[L]
        out = cg.run(feeds)
        want = (self.batch, self.kv_heads, 1, self.hd)
        for L in range(self.layers):
            nk, nv = out[f"new_k.{L}"], out[f"new_v.{L}"]
            if nk.shape != want or nv.shape != want:
                raise RuntimeError(
                    f"第 {L} 层 K/V 形状不对：{nk.shape}/{nv.shape}，应为 {want}"
                    f"（bucket={bucket} pos={pos} cap={self.cache.cap}）")
            self.cache.k[L][:, :, pos] = nk[0, :, 0]
            self.cache.v[L][:, :, pos] = nv[0, :, 0]
        self.cache.pos = pos + 1
        self.stats["decodes"] += 1
        return out["hidden_out"]

    def close(self):
        for d in (self._prefill, self._decode):
            for cg in d.values():
                try:
                    cg.close()
                except Exception:
                    pass
        self._prefill.clear()
        self._decode.clear()

def __getattr__(name):
    if name in ("PackLLMSession", "build_llm_pack", "LLM_PACK_FORMAT", "LLM_PACK_VERSION"):
        from . import pack_session
        return getattr(pack_session, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
