# B3 进度（2026-12-16）：规范 shape = 136×240

> 前一天的 `b_progress_2026-12-15.md` 里 135×240 的 11/24 段通过**作废**：
> 其中 7 段是拿错的空间尺寸学出来的（`inputs_for` 盲猜 shape）。

## 1. 为什么必须是 136×240

- 1080×1920 → latent 135×240。
- SDXL UNet 只有 2 次 downsample：lvl0=135×240、lvl1=67×120、lvl2=33×60，
  upsample 后 67×120 → 134×240（或按 ceil 算 68×120 → 136×240），
  与 `conv_in` 输出 135×240 不匹配（`unet.py` 的 Upsample = interpolate(scale 2) + conv，无裁剪）。
- 所以规范输入：**latent 补边到 136×240**（右/下各补 1 / 0）。
- 各层空间尺寸：lvl0 136×240、lvl1 68×120、lvl2 34×60。

## 2. `learn_seg.py` 的修正

- `inputs_for(mod, inames, sh, sw, ci, xch)`：显式传该段真实空间尺寸，不再从候选里试；
  通道确定性推导（up 段 `x`=xch、`skip`=ci−xch；其余 x=ci；emb=1280；ctx=2048）。
- `learn()` 按 `lvl=seg[4]` 每次 `ceil(/2)` 得 `(sh, sw)`。
- `main()` 默认 `--h 136 --w 240`。

## 3. 136×240 已通过（逐字节回填 0 差异）

| 段 | 结果 | 备注 |
|---|---|---|
| conv_in | PASS 0 B | |
| in1_res | PASS 0 B | n1/c1/emb/n2/c2 + 各自 bias |
| in2_res | PASS 0 B | |
| in3_down | PASS 0 B | op.weight = runs(ohwc) 11964 段 / 921600；op.bias 走 value-chain 记录表 |
| in4_res | PASS 0 B | 640 通道起点（lvl1） |

## 4. in3_down 的 bias 记录表：跨 shape 形状会变

136×240 下 `scan_tables` 找到 **0 张** 表（旧假设 `b == 0xFFFFFF` 失效）：

- 16 B 记录 `{u32 a, u32 b, f32 1.0, f32 bias}`；
- `b` 字段不再是常量：121600 起第一张表 `b` 低字节在 bf/7f/3f/ff 循环、高位含 0x0100；
- 记录顺序被置换（e.g. a=2880×63 出现在 a=2880×32 之前）；
- 前 160 条一套（a 从 0 开始走 2880 步进），924160 起按 160 条重置 `a`、`b` 回到 0xFFFFFF；
- 全表 320 条，跨 921600..926704。

⇒ 不再依赖表头字段，`find_bias_recs(ci, v)` 改成**按值配对**：
扫所有 4 字节偏移，`f32@+8 == 1.0` 且 `f32@+12` 位模式落在 bias 取值集合里；
按值分组，每组候选数必须等于该值的元素数，否则返回 None（同值记录可互换——写入的是同一个值）。

## 5. 跨 shape 的落点位移（in1_res 135×240 → 136×240）

结构完全一致（phase rho=160、chunk=460800/204800；grouped 2×160、copies[462080, 924160]；slotvec），
只是基址整体平移：

| 条目 | 135×240 | 136×240 | Δ（值） |
|---|---|---|---|
| emb.weight base | 14576 | 14832 | +256 |
| c1.weight base | 424176 | 424432 | +256 |
| c2 group bases | 1354736 / 2740976 | 1354992 / 2741232 | +256 |
| n1.bias | 2528 | 4064 | +1536 |
| emb.bias | 20448 | 21984 | +1536 |
| c1.bias | 25568 | 27104 | +1536 |
| n2.bias | 2691552 | 2692064 | +512 |
| c2.bias | 2706912 | 2707424 | +512 |

都是 256 / 512 / 1536 的倍数 → 像是「按 shape 的块分配」而非逐字节公式；
后续要公式化的是这些 base 的分配器行为（B3 尾声 / B4 之前的长期项）。

## 6. 运行状态（11:10 更新）

- **14/24 段 PASS**（逐字节回填 0 B）：conv_in, in1_res, in2_res, in3_down, in4_res, in5_res,
  in6_down, in7_res, out, out6, out7, out8, in4_tr, in5_tr。
- 运行中：**in8_res**（10:48 重启，上限 6500，约 70 分钟）。
- 后台守护 `bench/wait_then_chain.ps1` 已启动（日志 `artifacts/layout/b136_launcher.log`）：
  等 in8_res 进程退出 → 先跑 `bench/fix_in4_tr.py`（修 in4_tr 的 ff.bias 落点）→ 再跑
  `bench/run_remaining_136.ps1` 串行链：
  in8_tr(15000), mid(16000), out0(16000), out1(16000), out2(16000), in7_tr(15000),
  out3(13000), out4(13000), out5(13000)。按单核 ~0.46M 参数/分钟估算共 ~87 h。
- 日志：`artifacts/layout/b136_<seg>.log`（UTF-8）；
  segmap：`artifacts/layout/<seg>_segmap_136x240.json`。

## 7. 新发现：blocks.*.ff.bias 是 f32 相位槽（phasevec）

- `blocks.*.ff.bias`（640 维，1D）**不是** f16 槽，也不是 16 B 记录表的 bias 字段；
  它占 640 个 **16 B 步距的 f32 槽**，值是 `f32(f16(w))`，按相位公式置换：
  - `rho = 320`、`chunk = 640`、`block = 32`、`step = 1`、`period = 10`（与 PhaseConv cin=1 同款公式）
  - in5_tr 里：blocks.0 base=19573484、blocks.1 base=39766764（字节偏移，步距 16）
  - 全部 640/640 精确 f32 相等（不是近似）。
- 之前 in4_tr 的 ff.bias 走 runs-rule 是「同值 f16 词巧合匹配」：回填 0 B 但语义错；
  in5_tr 的 blocks.1.ff.bias 走 bit-probe 完全错（差 1275 B）。
- 代码：`layout.py` 新增 `PhaseVec`（kind=`phasevec`）；`learn_seg.py` 新增
  `find_phasevec(ci, v)`（1D 未映射参数先试它：稀有值锁候选基址 → 扫 block/step/period/rho 组合，
  全元素精确比对）。已在 in5_tr ci 上验证能自动认出两个 ff.bias，且不会误报其它 1D 参数。
- in5_tr 已用 `bench/fix_in5_tr2.py` 改成 phasevec 条目 → 回填 0 B（46 参数）→ PASS。
- 注意：其它走 runs-rule / bit-probe 的 f16 slotvec 条目（GN γ 等）位置呈规整的 16 B 槽阵列
  （步距 32 B + 周期性间隙），形态像真布局；但语义正确性仍待 B4 功能对拍（13.4 的换权 cos 检验）确认。
- block0→block1 平移复用**不成立**（136×240 下 base 位移不是定值），见上一轮结论。