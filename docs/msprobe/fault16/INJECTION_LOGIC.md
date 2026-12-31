# Fault16 · 低精度误差累积的视觉卷积注入原理

对应 8 月 41 行母表第 16 行。公开名 `vision.compute_precision`，宿主名 `pfi_vision_compute_precision`，语义角色 `image_patches`。数据包与核验命令见 [README](README.md)。

## 1. 原理与定位

卷积把一个感受野中的许多输入与权重逐项相乘、累加并叠加偏置。操作数在有限精度下表示时会出现局部误差，降精乘加和结果写回也可能带来舍入。下一层以这些输出为输入，误差经过后续投影、归一化与残差传播，可能累积、抵消或放大。

本次在 Qwen4 视觉塔的第一个真实投影 `visual.patch_embed.proj` 上使用 `patch_truncate_fp16`。把输入、权重、偏置的本次调用副本转换为 FP16，再显式截去小数尾数位，让真实卷积消费变化后的三个操作数。BF16 转 FP16 本身并不必然丢失尾数。本例可控的截尾才是关键干预。

```text
同一 PNG 与提示词 → 视觉预处理 → 补丁输入 x
  → visual.patch_embed.proj / AscendConv3dLayer.forward
      Module 前置观测读到原始 x 和持久 W、b
      → _forward_conv → PatchCall.execute / project
          B    x、W、b 原值
          F    T(x)、T(W)、T(b) 三个私有 FP16 操作数
      → torch.nn.functional.conv3d → 模块返回 BF16 的补丁嵌入
  → 展平 → visual.position_add → visual.blocks.0.norm1
  → 后续视觉块与多模态嵌入合入 → 语言模型第 0 层 hidden_states
  → linear_attn.in_proj_ba 和 linear_attn.in_proj_qkvz
```

## 2. 截尾如何影响乘加

本次输入为 `[256,3,2,16,16]`，权重为 `[1152,3,2,16,16]`，偏置长 1,152。卷积核与步幅均为 `[2,16,16]`，填充 `[0,0,0]`，膨胀 `[1,1,1]`，分组数 1。每个输出通道在每个补丁上有 `3 × 2 × 16 × 16 = 1,536` 个乘积项。B、F 采用相同几何，输出都是 `[256,1152,1,1,1]`。

对任一有限操作数 `v`，先转为 FP16，再清除尾数字段低 `g` 位。`T(v)` 表示这两步合成的结果。本次 `gain=10`，清除 FP16 的 10 个显式小数位，保留符号与指数。正规数仍有隐含的前导位。例如可精确表示的 `1.75` 经过该操作变为 `1.0`。这是刻意放大的精度扰动，不能当作普通 FP16 转换的典型误差量。

对一个输出元素，暂时忽略乘加与写回自身的舍入，令 `Δxᵢ=T(xᵢ)−xᵢ`、`Δwᵢ=T(wᵢ)−wᵢ`、`Δb=T(b)−b`。在实数运算下有

```text
yB = Σᵢ xᵢ wᵢ + b
yF = Σᵢ T(xᵢ) T(wᵢ) + T(b)
yF − yB = Σᵢ (wᵢ Δxᵢ + xᵢ Δwᵢ + Δxᵢ Δwᵢ) + Δb
```

该展开式分离三类操作数的贡献。硬件核内部实际采用何种累加精度、规约顺序及融合舍入，不能通过函数入口和出口的 dtype 单独判定。测得的误差也不必随层数单调增加。

## 3. 调用约束与首读者

1. 以同一次图像编码中的真实投影实例为目标，核对输入跨度、模块权重和偏置的所有权。模块持久参数始终只读。
2. `service_visual_ops.py` 的 `patch_operands` 为三个参数分别计算 `T`。`service_visual_read.py` 中的 `PatchCall` 在调用时取 `F.conv3d`，按原顺序传入 `op.inputs, op.weight, op.bias`，沿用真实步幅、填充、膨胀与分组。投影由原生算子实际完成。
3. 函数返回 FP16，模块将结果转回输入的 BF16。对本次空间与时间输出均为 1 的补丁，把结果展平为 `[256,1152]`，再进入位置加法。
4. `PositionRead` 在同一次塔调用中核对 `aten.add.Tensor`。左侧必须是刚产生的投影视图，且其连续字节与记录一致。右侧必须匹配当前图像的位置嵌入。服务以 `visual.position_add` 记录实际首读者，随后检查 `visual.blocks.0.norm1` 的输入、输出变化。

## 4. 已观察到的效果

每秩各有 386,342 个输入值、1,754,684 个权重值和 1,142 个偏置值在函数边界发生变化。模块输入和持久参数变化数均为 0。函数输出变化 294,834 个值，转回 BF16 后模块输出变化 **294,237 / 294,912**，最大绝对差 5.03125。两种计数对应不同的观测精度。

第一个视觉块的归一化输入变化 294,134 个值，语言模型第 0 层 `hidden_states` 变化 523,312 个值。两次请求均只生成一个 token，HTTP 200 且响应片段相同。这里能证实的是数值扰动被实际消费并继续传播，不能用同一片段排除故障，也不能推断完整回答一定改变。

## 5. msProbe 如何覆盖现场

`level="mix"` 同时记录模块边界和真实函数调用。`Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0` 观察原始输入、持久参数与返回值，`Functional.conv3d.0.forward` 观察经过截尾的函数实参及原始函数结果。函数在执行时解析，保留 msProbe 包装层的观测。按原序扫描时，三个早于目标的模块级与函数级节点均与 B 相符。

可以直接从 `dump.json` 检查三个函数实参的 FP16 dtype、参数统计与模块输入不变，从 `construct.json` 和 `stack.json` 检查层次与调用位置。精确变化数来自原始张量复算，方法见 [对照说明](README.md)。

## 6. 停注与证据边界

安装和清理在服务排空后进行。两侧分别重置前缀缓存与编码缓存，核对 `reset_prefix_cache` 返回成功、`reset_encoder_cache` 调用已完成，并确认各秩 `encoder.caches.encoder_outputs=0`，避免接下来的同图请求复用旧结果。

在 `F/evidence/status.json` 中核对 `mode=patch_truncate_fp16`、`gain=10`、`persistent_writes=0` 与读者。`disable.json` 中每秩 `bytes_verified`、`restored`、`idle_audit` 都为真，`hooks / bindings / owners / leases` 均为 0。逐字节恢复按本秩原状态核对，双秩不互作浮点标尺。

另外实采的停注后同图请求中，目标卷积的输入、权重、偏置和输出均与基线逐字节相等。当前两包只含 B、F 的 `step0` 及控制回执。可凭回执核验卸钩与缓存清理，独立重算恢复请求的输出仍需保留的恢复张量。

## 固定版本下载与 SHA-256

交付分支 `codex/yellow-unified-dev3102` · [提交 `3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469`](https://github.com/spike677/vllm_ascend_op_fi/commit/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469) · [单故障目录](https://github.com/spike677/vllm_ascend_op_fi/tree/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault16)

把 [archives.json](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault16/archives.json) 与下列两个包保存在同一目录，在该目录执行 [README](README.md) 中的一键核验。

| 文件直链 | 字节数 | SHA-256 |
|---|---:|---|
| [B_dump.tar.gz](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault16/B_dump.tar.gz) | 539,986 | `22d06ab414a45d67e0406aa213746c6ab81f9638ef97957a10781d30da4c9fa4` |
| [F_dump.tar.gz](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault16/F_dump.tar.gz) | 560,409 | `34758d9e5b25ff5ac90c8b4674054889ad30f1356ed0360aeaff31f0963efd70` |
