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
``IRSegmentExecutor`` 做数值对拍（不依赖外部推理运行时）。
"""

from __future__ import annotations

import os
import re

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
        self.stats = {"prefills": 0, "decodes": 0, "prefill_bucket": None, "decode_bucket": None,
                      "refills": 0, "last_refill": None}

    # ------------------------------------------------------------------ 热切换
    @staticmethod
    def _as_np_weight(value):
        if isinstance(value, np.ndarray):
            return value
        if hasattr(value, "detach"):
            return value.detach().cpu().numpy()
        if hasattr(value, "cpu") and hasattr(value, "numpy"):
            return value.cpu().numpy()
        return np.asarray(value)

    def _map_llm_state_dict(self, sd: dict) -> dict:
        """把 HF/qwen 检查点权重名映射成 pack 内部权名（不含常量）。

        当前覆盖 ``llama.build`` 生成的 LLaMA/Qwen2 pack：线性层权重需转置；
        rmsnorm/linear 之外的小常量（rn.two/eps、rope、mask、scale 等）保持
        模板原值，不随 checkpoint 改变。
        """
        if not isinstance(sd, dict):
            raise TypeError("weight_values 必须是 state_dict 风格的字典")
        # 兼容 {'state_dict': {...}, 'epoch': ...} 训练检查点包装
        for wrap in ("state_dict", "model_state_dict"):
            inner = sd.get(wrap)
            if isinstance(inner, dict):
                sd = inner
                break
        internal: set[str] = set()
        for seg in self.pack.segments:
            for w in seg.get("weights", []):
                internal.add(str(w.get("input") or w.get("name")))
        mapped: dict[str, np.ndarray] = {}
        missing: list[str] = []
        for name in sorted(internal):
            candidates: tuple[str, ...] = ()
            transpose = False
            if name == "final_norm.weight":
                candidates = ("model.norm.weight", "norm.weight")
            else:
                m = re.match(r"^L(\d+)\.([A-Za-z0-9_]+)\.(weight|bias)$", name)
                if not m:
                    continue
                L, part, kind = m.groups()
                if part == "rn1" and kind == "weight":
                    candidates = (f"model.layers.{L}.input_layernorm.weight", f"L{L}.rn1.weight")
                elif part == "rn2" and kind == "weight":
                    candidates = (f"model.layers.{L}.post_attention_layernorm.weight", f"L{L}.rn2.weight")
                elif part in ("q", "k", "v", "o"):
                    proj = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}[part]
                    if kind == "weight":
                        candidates = (f"model.layers.{L}.self_attn.{proj}.weight",
                                      f"L{L}.attn.{part}.weight")
                        transpose = True
                    else:
                        candidates = (f"model.layers.{L}.self_attn.{proj}.bias",
                                      f"L{L}.attn.{part}.bias")
                elif part in ("gate", "up", "down"):
                    proj = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[part]
                    if kind == "weight":
                        candidates = (f"model.layers.{L}.mlp.{proj}.weight",
                                      f"L{L}.ff.{part}.weight")
                        transpose = True
                    else:
                        candidates = (f"model.layers.{L}.mlp.{proj}.bias",
                                      f"L{L}.ff.{part}.bias")
                else:
                    continue
            hit = next((k for k in candidates if k in sd), None)
            if hit is None and name in sd:
                # 也接受直接按 pack 内部权名传入（如 L0.q.weight），此时已按池布局存好
                hit = name
                transpose = False
            if hit is None:
                missing.append(candidates[0])
                continue
            arr = self._as_np_weight(sd[hit])
            if transpose:
                arr = np.ascontiguousarray(arr.T)
            mapped[name] = arr
        if missing:
            raise KeyError(
                f"LLM state_dict 缺少 {len(missing)} 个模型权重（如 {missing[:3]}）；池未做任何改动"
            )
        if not mapped:
            raise KeyError("LLM state_dict 没有匹配到 pack 内的任何模型权重；池未做任何改动")
        return mapped

    def refill_weights(self, weight_values: dict | None = None, *,
                       native_weights: str | None = None, reset_cache: bool = True) -> dict:
        """同拓扑原地换权重（NPU 池重灌，零编译、不重建已加载 blob）。

        ``weight_values`` 可直接传 HF/Qwen2 的 state_dict（如
        ``model.layers.0.self_attn.q_proj.weight``）；内部映射到 pack 线性层
        并做转置，模板里的小常量（mask/rope/eps 等）保持原值。仅
        ``device='npu'``（内部 DynamicModelRuntime）支持。换权重后旧 KV cache
        已失去意义，默认 ``reset_cache=True`` 清掉。``native_weights`` 走底层
        ``DynamicModelRuntime.refill_weights``，要求原生文件包含 pack 的全部
        池权重条目（含模板常量），一般直接传 ``weight_values`` 更省事。
        """
        runtime = getattr(self.executor, "runtime", None)
        if runtime is None or not hasattr(runtime, "refill_weights"):
            raise RuntimeError(
                "当前 PackLLMSession 使用 CPU IR 执行器，没有 NPU 共享池，不能原地换权重；"
                "请用 device='npu' 打开 NPU 池，或新建会话/重建 pack"
            )
        if weight_values is not None and native_weights is not None:
            raise ValueError("weight_values 与 native_weights 只能二选一")
        if weight_values is None and native_weights is None:
            raise ValueError("需要提供 weight_values 或 native_weights")
        if native_weights is not None:
            stats = runtime.refill_weights(native_weights=native_weights)
        else:
            mapped = self._map_llm_state_dict(weight_values)
            stats = runtime.refill_weights(mapped, partial=True)
            stats["mapped_weights"] = len(mapped)
        if reset_cache:
            self.reset()
        self.stats["refills"] = int(self.stats.get("refills", 0)) + 1
        self.stats["last_refill"] = stats
        return stats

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