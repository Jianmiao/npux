# N00（2026-12-19）多目标平台适配：3720/4000/5010/5020 离线编译打通

## 结论

无 Ultra 2/3 实机的前提下，先把 NPUX 从「硬编码 Meteor Lake NPU3720」改成
「按目标平台选 `deviceID/tiles/兼容串`」，并用同一个 VCL 编译器离线验证了四代目标：

- 目标表：`3720`（MTL/ARL）、`4000`（Lunar Lake）、`5010`（Panther Lake）、`5020`（Wildcat Lake）
- `bench/n00_multi_target_compile.py`：**4/4 目标 OK**（每目标 Relu + MLP 两张图，共 8 个 blob 全部产出且平台串匹配）
- 四目标 `QueryNetwork` 均正常返回（Relu 3 层 / MLP 5 层）
- `compat.check_blob(target=...)` 对正确平台通过、对错误平台全部拦截
- 本机 3720 回归保持原样（自动探测 3720、默认编译与 blob 兼容串不变）
- 新增 `tests/test_npu_targets.py` **16 passed**；全量 pytest **629 passed**（558.62s，613 + 16）

**边界（重要）**：这只证明「编译层 + 兼容预检 + 目标选择」跨代可用；
二代/三代真实设备上的 `ZE_extension_graph` DDI ABI 和驱动执行尚未验证。
拿到 Intel AI PC Cloud 的 `BM-LNL` / `BM-PTL` 实例后，先跑
`bench/npu_target_probe.py --json` 探测，再决定是否直接执行或补运行时适配。

## 平台表（来源：本机 `npu.inf` + VCL 编译器内置平台名实测）

| 平台号 | 代际 | PCI device id | 默认请求 tiles | 实测 blob 兼容串 |
|---|---|---|---:|---|
| 3720 | Meteor Lake / Arrow Lake (NPU 3) | `0x7D1D` / `0xAD1D` | 2 | `compiler=8.4;npu=3720;t=2;elf=1.2.0;mi=7.0.4` |
| 4000 | Lunar Lake (Ultra 2 / NPU 4) | `0x643E` | 6 | `compiler=8.4;npu=4000;t=4;elf=1.2.2;mi=11.4.10` |
| 5010 | Panther Lake (Ultra 3 / NPU 5) | `0xB03E` | 3 | `compiler=8.4;npu=5010;t=3;elf=2.0.0;mi=11.13.0` |
| 5020 | Wildcat Lake (NPU 5 档) | `0xFD3E` | 1 | `compiler=8.4;npu=5020;t=1;elf=2.2.0;mi=11.13.0` |

说明：4000 默认请求 6 tile，但编译器按模型/平台实际选择 `t=4`（VCL 允许低于
max tiles 编译）；因此 `compat` 预检只比对 `compiler` 与 `npu`，`t` 仅记录不强制比对
（与原 `compat` 口径一致，新增解析 `t/elf/mi` 供诊断）。

## 离线编译验收数据（`docs/n00_multi_target_compile.json`）

| 平台 | 图 | blob 大小 | 兼容串 | QueryNetwork 层数 |
|---|---|---:|---|---:|
| 3720 | relu | 25,344 B | `compiler=8.4;npu=3720;t=2;elf=1.2.0;mi=7.0.4` | 3 |
| 3720 | mlp | 26,880 B | 同上 | 5 |
| 4000 | relu | 34,640 B | `compiler=8.4;npu=4000;t=4;elf=1.2.2;mi=11.4.10` | 3 |
| 4000 | mlp | 36,408 B | 同上 | 5 |
| 5010 | relu | 34,936 B | `compiler=8.4;npu=5010;t=3;elf=2.0.0;mi=11.13.0` | 3 |
| 5010 | mlp | 36,056 B | 同上 | 5 |
| 5020 | relu | 28,632 B | `compiler=8.4;npu=5020;t=1;elf=2.2.0;mi=11.13.0` | 3 |
| 5020 | mlp | 29,728 B | 同上 | 5 |

每个用例还验证了 `wrong_target_rejected=True`（把 blob 按另一平台预检会被 `CompatError` 拦下）。

## 改动清单

| 文件 | 内容 |
|---|---|
| `npux/targets.py`（新增） | `NpuTarget` 平台表；`NPUX_NPU_TARGET` 环境覆盖 → 本机 Level Zero deviceId 探测 → 默认 3720 的解析链；`probe_device_ids()` |
| `npux/vcl.py` | `Compiler(target=...)`；默认 `device_id/tiles` 改为按目标解析；`CompilerInfo` 增加 `target/device_id/tiles`；保留显式 `device_id` 兼容 |
| `npux/compat.py` | 兼容新格式 blob（`MetadataSection`/`compatibility_string`，不再假设 `.metadata`）；解析 `t/elf/mi`；`runtime_info()` 不再写死 `npu=3720`；`check_blob(..., target=)`；关闭文件句柄 |
| `npux/device.py` | `NPU_DEVICE_IDS` 汇总所有平台；`open_devices()` 默认打开全部 NPU device id + GPU；`NPU_DEVICE_ID` 保留 3720 兼容别名 |
| `npux/memory/__init__.py` | 共享池按全部 NPU device id 选择，不再只认 3720 |
| `npux/backends/npu/__init__.py` | 编译 meta 写入 `target/device_id/tiles`；`cache_tag` = 目标平台 + 编译器版本 |
| `npux/frontend/torch_export.py` | 进程内编译缓存键附加 `backend.cache_tag`，防止跨目标复用 blob |
| `npux/blob.py` | 读文件改为 BytesIO 读取后关闭，避免 Windows 下临时 blob 文件被占用 |
| `npux/__init__.py` | 导出 `NpuTarget/list_targets/resolve_target/target_by_platform` |
| `bench/n00_multi_target_compile.py`（新增） | 四目标 × 两图离线编译 + 兼容预检 + QueryNetwork，产出 `docs/n00_multi_target_compile.json` |
| `bench/npu_target_probe.py`（新增） | 可单拷到云 AI PC 的标准库探针：枚举 Level Zero 驱动/扩展/设备属性、识别平台、探测 `ZE_extension_graph`、可选跑 npux Runtime/Compiler/最小图 |
| `bench/npu_target_probe.ps1`（新增） | 无 Python 依赖的 Windows PowerShell 5.1 探针：P/Invoke `ze_loader.dll` 枚举驱动/扩展/设备 ID、检查 `ZE_extension_graph`、附带 Windows PnP 设备与驱动版本；本机 3720 实测通过 |
| `tests/test_npu_targets.py`（新增） | 16 项：目标表/解析/环境覆盖/Compiler 设备描述/四目标离线编译与 compat/后端 meta 与缓存标签 |

## 关键发现与边界

1. **编译库本身已多平台化**：当前 OpenVINO 2026.5 的 `openvino_intel_npu_compiler.dll`
   内含 `NPU3720 / NPU4000 / NPU5010 / NPU5020 / NPU6010` 平台符号；
   无需安装多份 OpenVINO 即可离线编译 4000/5010/5020。
2. **新平台 blob 的 ELF 节名不同**：3720 使用 `.metadata` + 旧节名；4000/5010/5020
   使用 `MetadataSection` / `compatibility_string` 及 `task.dma.*` 等新节名。
   `compat.read_compatibility()` 已兼容两种格式；`npux.diffusion.elf` 的自研 ELF
   布局解析仍按 3720 标定，若以后用「无编译 blob 直接执行」路径上二代/三代，需要单独适配。
3. **运行时 ABI 未验证**：`zero.Runtime` 依赖 UMD 的 `ZE_extension_graph` DDI 表
   （固定表项索引）。只有拿到 Lunar Lake / Panther Lake 实机或云实例，才能确认
   该表布局与当前驱动一致；`bench/npu_target_probe.py` 会先检查扩展是否存在。
4. **能力表仍是 3720 标定**：`s2_op_capability` 等静态能力矩阵未按 4000/5010/5020
   重新 QueryNetwork 标定；后续可在本机用 `Compiler(target=...).query_network()` 做跨代差异表。

## 本机探针结果（3720）

```
Level Zero: loaded=True init=0x0 graph_ext=True error=None
  device 0x7d55 Intel(R) Arc(TM) Graphics
  device 0x7d1d Intel(R) AI Boost known_target=3720
  driver[1]: graph=True ...
npux: resolved_target=3720, compiler ok (blob 25344 B, npu=3720), runtime ok
```

## 验收

- `python -m pytest tests/test_npu_targets.py -o addopts="" --disable-warnings -q` → **16 passed**
- 全量 pytest：**629 passed**（558.62s，613 + 16）
- `bench/selfcheck.py --full`：**ALL GREEN 3 项**（621.6s，单测 609.4s；见 `bench/selfcheck.json`）
- 下一步（需云实例）：申请 Intel AI PC Cloud `BM-LNL` / `BM-PTL`，上传 `bench/npu_target_probe.py`
  执行 `python npu_target_probe.py --json` 回传设备号/扩展/兼容串；确认 ABI 后跑 `NpuBackend`
  最小图实机 smoke；若 ABI 不同，再按目标驱动补 `zero.py` 适配。