"""LLM 的通用 WeightPack 会话：prefill/decode 分桶 + 显式 KV cache 张量接口。

与 ``LLMEngine`` 的区别：这里不各自持有权重与后端编译结果，而是把 prefill 各桶
和 decode 各桶都导出成同一个 WeightPack 里的独立 segment（共享一块 weights.bin），
会话按输入长度/历史位置选段执行；KV cache 以显式张量命名
``past_k.<L>`` / ``past_v.<L>`` 喂给 decode 段，新 K/V 由段输出 ``new_k.<L>`` /
``new_v.<L>`` 交回 Python 侧写入 cache，NPU 图内不需要 ScatterND。

权重包 metadata 里记录 LLM 规格::

    {"llm": {"format": "npux-llm-pack", "version": 1,
             "hidden_size": 32, "layers": 2, "kv_heads": 2, "head_dim": 8,
             "batch": 1, "theta": 10000.0,
             "prefill": {"4": "prefill_4"},
             "decode": {"8": "decode_8"}}}

这样同一份 WeightPack 可直接给 CLI/HTTP/NPU/CPU 执行器使用，也可以在 CPU 上用
``IRSegmentExecutor`` 做数值对拍（不依赖 ONNX/OpenVINO）。
"""

from __future__ import annotations

import os

import numpy as np

from . import KVCache, rope_row
from ..frontend.builders import llama as _llama

LLM_PACK_FORMAT = "npux-llm-pack"
LLM_PACK_VERSION = 1


def _select_bucket(buckets, need: int) -> int:
    hit = next((b for b in buckets if b >= need), None)
    if hit is None:
        raise ValueError(
            f"没有可覆盖长度 {need} 的桶（已有桶 {buckets}）；请用更大的桶重建 pack"
        )
    return int(hit)


def build_llm_pack(
    cfg: dict,
    sd: dict,
    out_dir: str,
    *,
    prefill_seqs=(16,),
    decode_buckets=(16, 32),
    batch: int = 1,
    with_qkv_bias: bool = False,
    weight_dtype: str = "float16",
    name: str = "llm",
    log=None,
):
    """把 prefill 各序列长度与 decode 各 cache 桶导出成同一个 WeightPack。"""
    from ..dynamic.multi_export import build_segment_pack

    c = _llama._cfg(cfg)
    hd = int(c.get("hd") or (c["hidden"] // c["heads"]))
    prefill_seqs = sorted({int(s) for s in prefill_seqs})
    decode_buckets = sorted({int(b) for b in decode_buckets})
    if not prefill_seqs:
        raise ValueError("prefill_seqs 不能为空")
    if not decode_buckets:
        raise ValueError("decode_buckets 不能为空")

    specs = []
    prefill_map, decode_map = {}, {}
    for seq in prefill_seqs:
        seg = f"prefill_{seq}"
        g = _llama.build(
            c, sd, batch=batch, seq=seq, name=f"{name}/prefill{seq}",
            with_qkv_bias=with_qkv_bias, emit_kv=True,
        )
        specs.append({"graph": g, "name": seg})
        prefill_map[str(seq)] = seg
    for bucket in decode_buckets:
        seg = f"decode_{bucket}"
        g = _llama.build(
            c, sd, batch=batch, seq=1, name=f"{name}/decode{bucket}",
            with_qkv_bias=with_qkv_bias, past_len=bucket, emit_kv=True,
        )
        specs.append({"graph": g, "name": seg})
        decode_map[str(bucket)] = seg

    meta = {
        "llm": {
            "format": LLM_PACK_FORMAT,
            "version": LLM_PACK_VERSION,
            "hidden_size": int(c["hidden"]),
            "layers": int(c["layers"]),
            "kv_heads": int(c["kv_heads"]),
            "head_dim": hd,
            "batch": int(batch),
            "theta": float(c["theta"]),
            "prefill": prefill_map,
            "decode": decode_map,
        }
    }
    return build_segment_pack(
        specs, out_dir, name=name, architecture="llm",
        weight_dtype=weight_dtype, metadata=meta, validate_dag=False, log=log,
    )


class PackLLMSession:
    """在通用 WeightPack 上按桶执行 LLM prefill/decode，KV cache 走显式张量。"""

    def __init__(self, pack, *, device: str = "cpu", executor=None, log=None):
        from ..dynamic.weightpack import WeightPack

        self.pack = pack if isinstance(pack, WeightPack) else WeightPack.load(str(pack))
        meta = (self.pack.data.get("metadata") or {}).get("llm")
        if not isinstance(meta, dict) or meta.get("format") != LLM_PACK_FORMAT:
            raise ValueError("该 WeightPack 不是 LLM 包（metadata 缺少 npux-llm-pack 描述）")
        ver = int(meta.get("version", 0))
        if ver != LLM_PACK_VERSION:
            raise ValueError(f"不支持的 LLM pack 版本：{ver}（期望 {LLM_PACK_VERSION}）")
        for k in ("hidden_size", "layers", "kv_heads", "head_dim", "batch", "prefill", "decode"):
            if k not in meta:
                raise ValueError(f"LLM pack metadata 缺少字段 {k!r}")

        self.hidden_size = int(meta["hidden_size"])
        self.layers = int(meta["layers"])
        self.kv_heads = int(meta["kv_heads"])
        self.head_dim = int(meta["head_dim"])
        self.batch = int(meta["batch"])
        self.theta = float(meta.get("theta", 10000.0))
        self.prefill_segments = {int(k): str(v) for k, v in meta["prefill"].items()}
        self.decode_segments = {int(k): str(v) for k, v in meta["decode"].items()}
        if not self.prefill_segments or not self.decode_segments:
            raise ValueError("LLM pack 需要至少一个 prefill 段和一个 decode 段")
        self._segments = {s.get("name"): s for s in self.pack.segments}
        for sname in list(self.prefill_segments.values()) + list(self.decode_segments.values()):
            if sname not in self._segments:
                raise ValueError(f"LLM pack 缺少声明的 segment {sname!r}")

        self._log = log or (lambda _s: None)
        self._own_executor = False
        if executor is None:
            if str(device).lower() == "cpu":
                from ..dynamic.ir_executor import IRSegmentExecutor

                executor = IRSegmentExecutor(self.pack, device="cpu", log=self._log)
                self._own_executor = True
            elif str(device).lower() in ("npu", "auto"):
                from ..dynamic.runtime import DynamicModelRuntime
                from ..dynamic.segment_graph import NPUExecutor

                runtime = DynamicModelRuntime(self.pack.pack_path or self.pack.base_dir, log=self._log)
                executor = NPUExecutor(runtime)
                self._own_executor = True
            else:
                raise ValueError(f"device 只支持 cpu/npu，收到 {device!r}")
        elif callable(executor):
            from ..dynamic.segment_graph import CallableExecutor

            executor = CallableExecutor(executor)
        self.executor = executor

        self.cache: KVCache | None = None
        self.stats = {"prefills": 0, "decodes": 0, "prefill_bucket": None, "decode_bucket": None}

    # ------------------------------------------------------------------ 执行
    def _run(self, seg_name: str, feeds: dict) -> dict:
        return self.executor.run_segment(self._segments[seg_name], feeds)

    def reset(self):
        self.cache = None

    def export_cache(self) -> dict[str, np.ndarray] | None:
        """显式 KV cache 张量：``{"past_k.L": (B,kv,cap,hd), "past_v.L": ...}``。"""
        if self.cache is None:
            return None
        return self.cache.tensor_dict()

    def import_cache(self, tensors: dict[str, np.ndarray], *, pos: int) -> KVCache:
        """从显式张量恢复 cache（例如从 HTTP/分布式对端传回的 KV 块）。"""
        self.cache = KVCache.from_tensor_dict(
            tensors, layers=self.layers, batch=self.batch,
            kv_heads=self.kv_heads, head_dim=self.head_dim, pos=pos,
        )
        return self.cache

    def prefill(self, hidden: np.ndarray) -> np.ndarray:
        """hidden: (batch, seq, hidden)。取 >=seq 的最小 prefill 桶，尾部补零后截回 seq。"""
        hidden = np.ascontiguousarray(hidden, np.float32)
        if hidden.ndim != 3 or hidden.shape[0] != self.batch or hidden.shape[2] != self.hidden_size:
            raise ValueError(
                f"prefill hidden 形状应为 ({self.batch}, seq, {self.hidden_size})，收到 {hidden.shape}"
            )
        seq = int(hidden.shape[1])
        if seq <= 0 or seq > max(self.prefill_segments):
            raise ValueError(
                f"prefill 长度 {seq} 超出 pack 支持范围 1..{max(self.prefill_segments)}"
            )
        bucket = _select_bucket(sorted(self.prefill_segments), seq)
        seg = self.prefill_segments[bucket]
        x = hidden
        if bucket != seq:
            x = np.zeros((self.batch, bucket, self.hidden_size), np.float32)
            x[:, :seq] = hidden
        out = self._run(seg, {"hidden": x})
        for key in ("hidden_out",):
            if key not in out:
                raise KeyError(f"prefill 段 {seg!r} 输出缺少 {key!r}，实际 {sorted(out)}")

        cache = KVCache(self.layers, self.batch, self.kv_heads, bucket, self.head_dim)
        for L in range(self.layers):
            nk = self._expect_kv(out, f"new_k.{L}", seg, bucket, why="prefill")
            nv = self._expect_kv(out, f"new_v.{L}", seg, bucket, why="prefill")
            cache.k[L][:, :, :bucket] = nk[:, :, :bucket]
            cache.v[L][:, :, :bucket] = nv[:, :, :bucket]
        cache.pos = seq
        self.cache = cache
        self.stats["prefills"] += 1
        self.stats["prefill_bucket"] = bucket
        return np.asarray(out["hidden_out"][:, :seq], np.float32)

    def decode(self, hidden: np.ndarray) -> np.ndarray:
        """hidden: (batch, 1, hidden) → 同形状输出；cache 前进一步。"""
        if self.cache is None:
            raise RuntimeError("先调 prefill（或 import_cache）")
        hidden = np.ascontiguousarray(hidden, np.float32)
        if hidden.shape != (self.batch, 1, self.hidden_size):
            raise ValueError(
                f"decode hidden 形状应为 ({self.batch}, 1, {self.hidden_size})，收到 {hidden.shape}"
            )
        pos = int(self.cache.pos)
        bucket = _select_bucket(sorted(self.decode_segments), pos + 1)
        if bucket != self.cache.cap:
            self.cache.grow(bucket)
        seg = self.decode_segments[bucket]

        cos, sin = rope_row(pos, self.head_dim, self.theta)
        mask = np.zeros((1, 1, 1, bucket + 1), np.float32)
        mask[0, 0, 0, pos:bucket] = -1e9
        feeds = {
            "hidden": hidden, "rope_cos": cos, "rope_sin": sin, "attn_mask": mask,
        }
        exp = (self.batch, self.kv_heads, bucket, self.head_dim)
        for L in range(self.layers):
            if tuple(self.cache.k[L].shape) != exp:
                raise RuntimeError(
                    f"第 {L} 层 cache 形状 {self.cache.k[L].shape} 与 decode 桶 {bucket} 不匹配（期望 {exp}）"
                )
            feeds[f"past_k.{L}"] = self.cache.k[L]
            feeds[f"past_v.{L}"] = self.cache.v[L]
        out = self._run(seg, feeds)

        want = (self.batch, self.kv_heads, 1, self.head_dim)
        for L in range(self.layers):
            nk = self._expect_kv(out, f"new_k.{L}", seg, 1, why="decode")
            nv = self._expect_kv(out, f"new_v.{L}", seg, 1, why="decode")
            if nk.shape != want or nv.shape != want:
                raise RuntimeError(
                    f"第 {L} 层 K/V 形状不对：{nk.shape}/{nv.shape}，应为 {want}（bucket={bucket} pos={pos}）"
                )
            self.cache.k[L][:, :, pos] = nk[:, :, 0]
            self.cache.v[L][:, :, pos] = nv[:, :, 0]
        self.cache.pos = pos + 1
        self.stats["decodes"] += 1
        self.stats["decode_bucket"] = bucket
        return np.asarray(out["hidden_out"], np.float32)

    def _expect_kv(self, out: dict, key: str, seg: str, seq: int, *, why: str) -> np.ndarray:
        if key not in out:
            raise KeyError(f"{why} 段 {seg!r} 输出缺少 {key!r}，实际 {sorted(out)}")
        arr = np.asarray(out[key])
        want = (self.batch, self.kv_heads, seq, self.head_dim)
        if arr.shape != want:
            raise RuntimeError(f"{why} 段 {seg!r} 的 {key} 形状 {arr.shape}，应为 {want}")
        return arr

    def close(self):
        self.cache = None
        if self._own_executor:
            try:
                self.executor.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False