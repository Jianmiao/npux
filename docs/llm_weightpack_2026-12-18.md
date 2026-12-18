
## LLM WeightPack 会话与显式 KV cache 张量接口（2026-12-18）

- 新增 `npux/llm/pack_session.py`：
  - `build_llm_pack(cfg, sd, out_dir, prefill_seqs=..., decode_buckets=..., batch, with_qkv_bias, weight_dtype)`：
    把 prefill 各序列长度桶与 decode 各 cache 桶导出为同一个 WeightPack 的互斥备选段，
    权重合并进同一块 `weights.bin`，metadata 写 `llm.format=npux-llm-pack`、
    `prefill`/`decode` 桶到段名映射及 `hidden_size/layers/kv_heads/head_dim/batch/theta`。
  - `PackLLMSession(pack, device="cpu"|"npu", executor=...)`：
    - `prefill(hidden)` 选 >= seq 的最小 prefill 桶，尾部补零计算后截回 seq，并将
      `new_k.L/new_v.L` 写入 cache；`decode(hidden)` 按 `pos+1` 选 decode 桶，自动
      `cache.grow()` 换桶，feed 显式 `past_k.L/past_v.L`、`rope_cos/rope_sin/attn_mask`。
    - 显式缓存接口：`export_cache()` 返回 `{"past_k.L": (B,kv,cap,hd), "past_v.L": ...}`，
      `import_cache(tensors, pos=...)` 在全新会话/跨进程恢复后继续 decode。
    - CPU 走 `IRSegmentExecutor` 自研 IR；NPU 走 `DynamicModelRuntime` + `NPUExecutor`。
- `npux/llm/__init__.py`：`KVCache.tensor_dict()` / `KVCache.from_tensor_dict()`，并懒导出
  `PackLLMSession` / `build_llm_pack` / `LLM_PACK_FORMAT` / `LLM_PACK_VERSION`。
- `npux/dynamic/multi_export.py`：`build_segment_pack(..., validate_dag=False)` 支持
  「互斥备选段」包（同名的 `new_k.L` 等输出不再被 DAG 唯一性校验拦截），metadata 标
  `pack_layout="alternatives"`；默认仍做 DAG 校验。
- 验证（2026-12-18）：
  - `tests/test_llm_pack.py` 4 项：tiny llama（hidden16/1 层/2 头/kv1）分桶 prefill（seq=3
    走桶 4 补零）+ decode 连续 6 步与 `LLMEngine` 逐步 cos > 0.99999，桶序列
    `[4,8,8,8,8,16]` 与 `cache.grow()` 路径覆盖；显式 cache 导出/新会话恢复一致；
    `KVCache.from_tensor_dict` 往返与异常；非 LLM pack 报错。
  - 真实 NPU（f16 权重 + `device="npu"`）：对比 CPU IR 会话，prefill cos=0.9999999，
    3 步 decode cos 全为 1.0，`prefill_bucket=4`、末步 `decode_bucket=8`。
  - 全量 `pytest tests -q` **88 passed**。
