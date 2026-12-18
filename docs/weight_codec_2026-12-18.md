
## WeightPack 存储精度：bfloat16 / int8（2026-12-18）

- 新增 `npux/dynamic/weight_codec.py`：
  - `f32_to_bf16_u16` / `bf16_u16_to_f32`（round-to-nearest-even）与 `encode_bf16` / `decode_bf16`；
  - `encode_int8`（2D 且元素数 >= min_numel 的权重做 per-output-channel 对称量化，返回 int8 数据 + f32 scale）与 `decode_int8`。
- `WeightPack` 新增：
  - `read_weight(name, segment=None)` / `read_weight_entry(w)`：f16/f32 原样返回，bfloat16 展开为 f32，int8 乘 per-channel scale 反量化为 f32；
  - `repack(out_dir, weight_dtype="float16"|"float32"|"bfloat16"|"int8", min_numel=256)`：复制 blob/IR 到新目录并重写 `weights.bin` + `pack.json`；int8 的 scale 追加在同一个池内，条目带 `scale_offset/scale_nbytes/scale_dtype/scale_shape`；`validate()` 校验 scale 越界。
- `IRSegmentExecutor._attach_pool_weights` 接入新存储格式：CPU/GPU 自研 IR 回退可直接从 bf16/int8 pack 读权重执行。
- 验证（2026-12-18）：
  - `tests/test_weight_codec.py` 4 项：bf16 编解码往返（32×64 随机权重最大相对误差 < 1%）；tiny MatMul+Add pack repack bf16/int8 后 CPU IR 输出对比原 f32：bf16 cos > 0.9999、int8 cos > 0.9999；int8 2D 权重被量化、1D bias 保留 f32；同目录/非法精度报错。
  - 真实包大小：`mobilenetv2_ir`（源 f16 6.98MB）→ int8 5.71MB（0.817×，1/106 权重被量化——其余是 4D 卷积权重，当前 int8 只量化 2D 权重）；`bert-base_ir`（14.17MB）→ int8 7.11MB（0.502×，4/9 权重被量化）。bf16 对原有 f16 包大小不变（同为 2 字节/元素）。
  - 全量 `pytest tests -q` **92 passed**。

## 边界

- 当前 WeightPack repack 的 bf16/int8 是**存储/回退侧**能力：CPU/GPU 自研 IR 执行器读取时反量化到 f32；NPU blob 仍按导出期 f16/f32 端口编译，尚未接 NPU 端 bf16/QDQ 图（后续项）。
- int8 目前只量化 2D 权重（MatMul/Linear）；4D 卷积权重、1D norm/bias 保留原精度。
