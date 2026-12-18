# X4 执行报告：动态 shape、控制流与鲁棒性（2026-12-18）

## 结论

X4 全部门禁通过：动态 batch 分桶编译与缓存命中、未知/超桶 shape 安全回退、
数据依赖控制流与 `torch.cond` 整体回退 eager、可选/非张量输入与未知算子可读回退、
原地/别名/随机/非法输入语义均有自动化测试。全量 `pytest tests` **143 passed**，
`bench/selfcheck.py --full` **ALL GREEN**。

## 实现

文件：`npux/frontend/torch_export.py`

- **按 shape/dtype 分桶**：`TorchExportRunner.from_module` 记录原始 module 与示例输入；
  输入签名与基准一致走已编译图；新 shape/dtype 在总元素数 ≤ `max_bucket_elems`
  时重新 `torch.export` + 编译为独立 child runner 并缓存，再次命中不重新导出/编译；
  超过 `max_bucket_elems`、无法转换输入的调用自动走纯 PyTorch fallback 并记录原因。
  桶数量受 `max_buckets` 限制，逐出最旧桶并关闭其编译资源；`close()` 清空全部桶。
- **shape guard**：直接构造的静态 `TorchExportRunner(ep)` 在输入 shape/dtype 不一致时
  抛可读 `TorchExportError`，并提示动态 shape 使用 `from_module` 分桶；输入个数
  不匹配、不可转换输入同样抛可读错误。
- **控制流/导出失败回退**：`from_module` 依次尝试 `torch.export.export(..., strict=True/False)`；
  两者失败时（如数据依赖 `if`）返回 eager 包装器（`degrade_reason="export_failed: ..."`）；
  导出成功但含 higher-order/控制流节点（如 `torch.cond`、`while_loop`、`scan`）时
  整体走 eager（`degrade_reason="control_flow: ..."`）；`strict=True` 下抛 `TorchExportError`。
  静态 `for range(n)` 仍正常导出并由 NPU 执行。
- **摘要字段**：`summary()` 新增 `buckets_compiled/bucket_hits/bucket_misses/
  bucket_eager_fallbacks/bucket_shapes/active_bucket/max_bucket_elems/eager_fallback`，
  命中桶时合并当前 active child 的切分/NPU 节点/编译/内存等摘要。

## 验证数据（`tests/test_xpu_x4_dynamic.py`，9 项）

| 场景 | 实测结果 |
|---|---|
| 动态 batch（基准 2；新 shape 1/4） | 每个新 shape 仅 export 1 次（共 2 次）；重复 shape 再跑 export 次数不变、child runner 复用、`compile_ms` 不变；`bucket_hits=1`、`bucket_misses=2`、`buckets_compiled=2`；输出 cos ≥0.9999、maxabs ≤5e-3 |
| 超桶 shape（base 16 元素，`max_bucket_elems=32`，输入 64 元素） | 走纯 PyTorch fallback，输出与 eager 逐位相等；`bucket_eager_fallbacks=1`，trace reason=`shape_out_of_bucket` |
| 静态 runner 输入异常 | 错 shape / float64 / 多输入 / 缺输入 / 非张量均抛 `TorchExportError` 可读错误 |
| 数据依赖 `if h.sum() > 0` | 导出失败自动 eager fallback；正/负分支输出与 eager 逐位相等；`strict=True` 抛错 |
| `torch.cond` | 检测到 higher-order `cond`，整体 eager fallback（正/负分支逐位一致） |
| 静态 `for range(3)` | 正常导出，NPU 节点 ≥3；动态 batch（2→3）分桶 1 次后结果一致 |
| 可选输入 / 未知 lowering | `y=None` 常态走已编译图，补传 `y` 安全回退 eager 并记 `non_tensor_or_optional_args`；`cumsum` 记 `unsupported_lowering:` 回退，结果一致 |
| 原地 / 别名 / 随机 | `clone().add_()` 不修改调用方输入；同张量双输入别名结果一致且输入不变；`rand_like` 两次输出不同且不写回输入 |
| 桶逐出与关闭 | `max_buckets=2` 时第三次新 shape 逐出最旧桶；被逐出 shape 再次调用重新建桶（miss+1）；`close()` 后桶清空 |

## 回归门禁

- `.\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q --disable-warnings` → `143 passed`
- `.\.venv\Scripts\python.exe bench\selfcheck.py --full` → `ALL GREEN 3 项`
- 仍然无 `weights.bin` 落盘、无 QDQ、无 ONNX/OpenVINO runtime 依赖；eager fallback 的
  `summary()` 中 `disk_weight_bytes_written=0`。