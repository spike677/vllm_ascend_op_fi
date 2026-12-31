# Fault32 · 输入数据类型强转低精丢失的视觉卷积注入原理

对应 8 月 41 行母表第 32 行。公开名 `vision.input_quant`，宿主名 `pfi_vision_input_quant`，语义角色 `image_patches`。数据包与核验命令见 [README](README.md)。

## 1. 原理与定位

输入激活在进入算子之前被转换为较窄的浮点格式时，多个不同的高精度值可能映射为同一个可表示值。把结果再转回原 dtype，只能用更宽的容器存储这个已舍入的数，原先被丢弃的位无法推回。即使输入输出形状和 dtype 都没变，卷积实际读取的输入也可能已经改变。

本次在 Qwen4 视觉塔入口 `visual.patch_embed.proj` 使用 `patch_input_e4m3fn`。干预对象只有本次调用的视觉补丁激活。模块的持久权重与偏置被直接传给真实卷积，从而把输入转换引起的误差与参数变化区分开。

```text
同一 PNG 与提示词 → 视觉预处理 → BF16 补丁输入 x
  → visual.patch_embed.proj / AscendConv3dLayer.forward
      Module 前置观测读到原始 x 和持久 W、b
      → _forward_conv → PatchCall.execute / project
          B    原输入 x、原权重 W、原偏置 b
          F    x → FP32 → E4M3FN → FP32 → BF16，得到 Q(x)
               原权重 W、原偏置 b 保持不变
      → torch.nn.functional.conv3d(输入, W, b)
  → BF16 补丁嵌入 → 展平 → visual.position_add
  → visual.blocks.0.norm1 → 后续视觉块与多模态嵌入合入
  → 语言模型第 0 层 hidden_states
  → linear_attn.in_proj_ba 和 linear_attn.in_proj_qkvz
```

## 2. 为什么还原 dtype 不能还原数值

E4M3FN 有 1 个符号位、4 个指数位和 3 个显式小数尾数位。`gain=3` 对应该格式的小数位数。以区间 `[1,2)` 为例，相邻正规数间隔为 `0.125`。原 BF16 能区分 `1.0` 和 `1.03125`，两者在此次最近可表示值转换后均为 `1.0`。再转回 BF16，接收方无法仅凭 `1.0` 判断原来的值是哪一个。

`service_visual_ops.py` 中的 `e4m3fn_inputs` 取脱离梯度的输入，转 FP32 后在 CPU 使用 `torch.float8_e4m3fn` 表示，再转 FP32、核对有限性，最后回到输入设备与 dtype。用 `Q` 表示这次往返。本次卷积本身使用 BF16 输入与参数，实验没有要求硬件在 FP8 中执行卷积。

下式描述一个输出元素在实数计算下的输入误差贡献，略去算子内部及输出写回自身的舍入。

```text
yB = Σᵢ xᵢ wᵢ + b
yF = Σᵢ Q(xᵢ) wᵢ + b
yF − yB = Σᵢ wᵢ (Q(xᵢ) − xᵢ)
ΔW = 0，Δb = 0
```

每个补丁输出通道涉及 `3 × 2 × 16 × 16 = 1,536` 个乘积项。各位置的误差受权重影响，可能叠加或抵消。该式解释了输入变化为何能进入输出，不要求每一个输出都发生变化。

## 3. 调用约束与首读者

1. 输入为 `[256,3,2,16,16]`，权重为 `[1152,3,2,16,16]`，偏置长 1,152。B、F 的卷积核和步幅都是 `[2,16,16]`，填充 `[0,0,0]`，膨胀 `[1,1,1]`，分组数 1。
2. `patch_operands` 仅为 `input_args[0]` 返回私有的 `Q(x)`。`PatchCall` 校验模块参数归属，以原权重、偏置作为 `input_args[1]` 和 `input_args[2]`，传递原始几何选项。没有向模块参数或原输入原址写回。
3. `F.conv3d` 在真实调用时解析，保留探针包装。返回的 BF16 投影形状为 `[256,1152,1,1,1]`，展平成 `[256,1152]` 的补丁序列。
4. `PositionRead` 在同一次视觉编码中观察 `aten.add.Tensor`，核对左操作数的视图归属与投影输出字节、右操作数与当前位置嵌入的对应关系。查询回执记录 `visual.position_add` 为真实首读者。再检查 `visual.blocks.0.norm1`，确认改变后的嵌入进入下游计算。

## 4. 已观察到的效果

每秩输入有 **364,688 / 393,216** 个元素改变，最大绝对差 0.03125。真实函数权重与偏置均为 0 变化。模块输入和持久参数也保持原值。模块输出变化 **265,918 / 294,912**，最大绝对差 0.102294921875。

进入第一个视觉块时，归一化输入变化 264,090 个元素，传至语言模型第 0 层时 `hidden_states` 变化 520,816 个元素。两次请求均为 HTTP 200，只生成了相同的单 token 片段。可以据此确认输入窄化和下游数值传播，不能据此推断完整回答的质量。

## 5. msProbe 如何覆盖现场

`level="mix"` 下，`Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0` 能看到原输入和扰动后的输出，`Functional.conv3d.0.forward` 则能看到已经转回 BF16 的 `Q(x)`。两个视角共同限定输入值改变的位置。当前图片的函数输入均值从 `-0.01165771484375` 变为 `-0.01116943359375`，范数却同为 `362`。只比较 dtype 或 Norm 会漏掉这里的变化。

对某些图片，甚至 `Max / Min / Mean / Norm` 都可能因舍入而相同。此时只看摘要会把首差推迟到后面的归一化层。先用 `construct.json` 和 `stack.json` 核对目标已执行，再依 `data_name` 对齐本秩原始张量，检查逐元素非零差、最大绝对差和权重偏置的字节一致性。若只有统计包，就应标明该处统计无法分辨，不能把下一层直接当成根因。

## 6. 停注与证据边界

安装与清理均在服务排空后重置受影响的前缀缓存和视觉编码缓存。核对 `reset_prefix_cache` 成功、`reset_encoder_cache` 完成，以及两秩 `encoder.caches.encoder_outputs=0`。这能避免下一次同图请求直接取回旧特征，也避免旧前缀继续消费故障期间的结果。

查 `F/evidence/status.json` 中的 `mode=patch_input_e4m3fn`、`gain=3`、`persistent_writes=0` 及首读者。`disable.json` 中每秩 `bytes_verified`、`restored`、`idle_audit` 均为真，且 `hooks / bindings / owners / leases` 归零。字节核对以本秩原始状态为参照。

本次另行保留的停注后请求已核实目标卷积输入、参数和输出与基线逐字节一致。当前两包只提供 B、F 的原始 `step0` 与控制回执。`disable.json` 可以复核停注成功，但无法单独复算恢复请求的张量。

## 固定版本下载与 SHA-256

交付分支 `codex/yellow-unified-dev3102` · [提交 `3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469`](https://github.com/spike677/vllm_ascend_op_fi/commit/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469) · [单故障目录](https://github.com/spike677/vllm_ascend_op_fi/tree/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault32)

把 [archives.json](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault32/archives.json) 与下列两个包保存在同一目录，在该目录执行 [README](README.md) 中的一键核验。

| 文件直链 | 字节数 | SHA-256 |
|---|---:|---|
| [B_dump.tar.gz](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault32/B_dump.tar.gz) | 539,986 | `22d06ab414a45d67e0406aa213746c6ab81f9638ef97957a10781d30da4c9fa4` |
| [F_dump.tar.gz](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault32/F_dump.tar.gz) | 559,312 | `03f44059cb9ad549d64e76f6f22bcdec434c970a07e95794dd6e17eda98640c3` |
