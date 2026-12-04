> 行号勘误（2026-12-04）：原“18 / variance_under4”演示归库行 30；库行 18 为 api_half。原件路径和 SHA 不变，已发布副本见勘误索引。

# 推理计算故障测试报告（B.1-r2 草稿）

本报告环境统称“测试验收环境”。第 7、14、30、16、17、32 行已由 r2 原件审查确认，另有 6 个视觉变体验证通过；其余库行待本次实测。不沿用 r1 结果作 r2 验收结论。

## 1.1 测试目的

验证 DemonCAT 将指定数值故障注入真实推理的能力，比较回答、NLL/PPL 与非有限值，检查设备监控及日志可见性，并验证 clean 后的推理、区域字节与资源恢复。这里的故障码是库行号和机制名，不是硬件故障码。

## 1.2 基本信息

日期：2026-12-04。测试执行：Codex；负责人审阅、截图另行进行。工具：r2 候选安装包、dcat 模拟入口（命令格式与现场 ELF 一致）、可选 dcatpfi-effect。源码、wheel、Native、登记及报告原件 SHA 在冻结前填入，当前不宣称已经发布。

## 1.3 环境与流程

环境原件采集时间：2026-12-04 11:31:45（北京时间）。命令、退出码及 stdout/stderr SHA 见 [环境清单](environment/manifest.json)。

| 项目 | 实测值 |
|---|---|
| 服务器 | Huawei TaiShan 200 (Model 2280) |
| CPU | Kunpeng-920，2 socket，共 128 核，aarch64 |
| 内存 | 410015760384 字节 |
| 磁盘 | 两块 MR9440-8i，各 1199705161728 字节；挂载分区见 lsblk 原件 |
| 操作系统 | openEuler 20.03 (LTS-SP3) |
| 内核 | 4.19.90-2112.8.0.0131.oe1.aarch64 |
| NPU | 物理卡 2、5，Ascend 910B4，各 32768 MiB HBM |
| 驱动 | npu-smi 25.5.0.b060 |
| 启动前设备状态 | 两卡 Health=OK，无运行进程；不是注入期间状态证明 |
| 容器软件 | 当前 r2 启动原件：vLLM 0.26.0、vllm-ascend 0.26.0rc1、torch 2.10.0+cpu、torch-npu 2.10.0.post4、CANN 9.1.0 |

```mermaid
flowchart LR
  H[单节点 Host：dcat 与可信宿主] --> S[vLLM-Ascend，Qwen3.8 W8A8，TP2]
  S --> N2[NPU 2：910B4]
  S --> N5[NPU 5：910B4]
  N2 <-->|SYS：PCIe 与 NUMA 路径，npu-smi 实测| N5
```

本机拓扑输出是 SYS，不能写为 HCCS。命令输出同时提供 HCCS 图例，但这不代表 2/5 的连接是 HCCS。

测试流程：起服务 → 基线推理 → 效果基线 → dcat 注入 → 故障推理及测量 → 注入时 npu-smi/slog 检查 → clean → 健康推理 → 效果报告 → 审计。

## 1.4 业务、模型、注入侧与分布

Qwen3.8-27B W8A8，vLLM-Ascend 0.26，TP2。注入侧：Host 侧 dcat 命令，作用在 NPU 推理 Worker 的算子计算上。文本、B8、8K、视觉、通信按各自 profile 分开启动。固定四题用于与 r1 比较；八题仅作为扩展测量。

每个用例保存真实原件与 SHA。数值变化不自动等同回答错误；NLL 下降也不写成退化；非有限值单独报告，不能丢弃位置后输出有限子集的 PPL。

| 报告类别 | 库行 | 数量 |
|---|---|---:|
| 量化与精度 | 2、3、9、10、11、31、37 | 7 |
| 激活与权重扰动 | 7、12、21 | 3 |
| 归一化 | 18、30 | 2 |
| 注意力与位置编码 | 6、26、28、35 | 4 |
| MatMul | 19、20、23、39 | 4 |
| 视觉计算 | 16、17、32 | 3 |
| 索引与视图别名 | 15、22、27 | 3 |
| KV 计算与存储 | 14、40、41 | 3 |
| 采样 | 24 | 1 |
| 通信 | 38 | 1 |
| 合计 | 每行仅计一次 | 31 |

### 实际推理入口及截图约束

请求经测试宿主持锁转发，一次只处理一个。只接受 temperature/seed/max_tokens/logprobs，HTTP max_tokens 范围 1–64，默认 temperature=0、seed=42；max_tokens≤4 时保留 ignore_eos=True 和 min_tokens=4。视觉请求固定附带经过 SHA 核对的一张图片。B8 是一次请求带八个 prompt，不是独立客户端并发。截图命令使用标准 JSON，现有 text/plain 自动演练原件不改写。


## 2.1 分类结果

当前 6 个库行完成 r2 原件审查，其他库行为“未验证”；视觉技术模板覆盖的 9 个变体均已通过。结果使用“业务连续，推理结果异常”“业务连续，数值偏差”“业务中断”“未验证”。按类别由逐行结果汇总，不把历史通过自动计入。

### R02 / external.row2_faulty_requant

| 字段 | 内容 |
|---|---|
| 用例名称 | 量化投影int8权重主体 |
| 用例编号 | Q38-R02-R2 |
| 故障码 | R02 / external.row2_faulty_requant（无硬件故障码） |
| 所属模块 | W.quant |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 真实int8 NZ主体加1并饱和裁剪；不是重新执行原重量化kernel |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.row2_faulty_requant"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row2_faulty_requant"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R03 / 3.act_fn_output_mantissa3_round

| 字段 | 内容 |
|---|---|
| 用例名称 | 融合SwiGLU输出 |
| 用例编号 | Q38-R03-R2 |
| 故障码 | R03 / 3.act_fn_output_mantissa3_round（无硬件故障码） |
| 所属模块 | A.precision |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 机理模拟：SwiGLU 的 BF16 输出固定保留 3 位显式尾数，最近偶数舍入；指数范围仍为 BF16，不是 E4M3 指数裁剪，也不是融合 gate 内部故障 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 3.act_fn_output_mantissa3_round"`，待截图。
2. 【注入命令】保存 `dcat "inject 3.act_fn_output_mantissa3_round"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R06 / external.row6_rope_clip4096

| 字段 | 内容 |
|---|---|
| 用例名称 | RoPE实际position输入 |
| 用例编号 | Q38-R06-R2 |
| 故障码 | R06 / external.row6_rope_clip4096（无硬件故障码） |
| 所属模块 | I.address |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 真实融合RoPE位置>=4096截断读4095；8K专用部署；非旧22代理。 |
| 预置条件 | profile=text_8192_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.row6_rope_clip4096"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row6_rope_clip4096"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；需实际位置达到4096的8K请求，不能用短prompt演示替代。

### R07 / external.module_input_gain

| 字段 | 内容 |
|---|---|
| 用例名称 | MLP 贡献变化（现象代理） |
| 用例编号 | Q38-R07-R2 |
| 故障码 | R07 / external.module_input_gain（无硬件故障码） |
| 所属模块 | A.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 现象：贡献丢失；dense模型无MoE超容量 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 业务连续，数值偏差；r2 实测审查通过，截图尚未开始 |

1. 【故障模式】保存 `dcat "show external.module_input_gain"`，待截图。
2. 【注入命令】保存 `dcat "inject external.module_input_gain"`，待截图。
3. 【npu-smi info 校验】注入期间原件 SHA `9a9da3b967a2bc643487412fc591347485ef7e2669ae986d5a5f5735020fead8`；该时刻两卡 Health=OK，仅代表该瞬间的设备观察。
4. 【NPU slog】已核查本容器 device/plog 与 vLLM 日志；本用例完整执行时段内未检索到 WARNING/ERROR。整窗仍有启动警告和停机 AsyncLLM 错误原件，见 text3-final-02-container-logs.json；未验证宿主全局 slog，不宣称整个系统无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；最终B.1实测本排序题回答未变；原4题NLL/PPL精确匹配历史。不得冒称本题回答异常。。

原件审查：[text3-a2-review.json](text3-a2-review.json)。ΔNLL=0.02862421145233061；PPL 比值=1.029037821178877；非有限值=0。原 4 题与 r1 精确比较通过（容差 0）；两 rank hidden/logits 恢复精确，审计四项全零。

回答原件：

**baseline**

```text


1, 2, 3
```

**fault**

```text


1, 2, 3
```

**health**

```text


1, 2, 3
```

### R09 / external.quant_result_saturation

| 字段 | 内容 |
|---|---|
| 用例名称 | W8A8投影DynamicQuant/QMM输入 |
| 用例编号 | Q38-R09-R2 |
| 故障码 | R09 / external.quant_result_saturation（无硬件故障码） |
| 所属模块 | A.quant |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 须证明真实scale除法及clip；仅改变反量化乘数不等价 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.quant_result_saturation"`，待截图。
2. 【注入命令】保存 `dcat "inject external.quant_result_saturation"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R10 / quant.batch_shared_scale

| 字段 | 内容 |
|---|---|
| 用例名称 | 同decode批次DynamicQuant共享scale |
| 用例编号 | Q38-R10-R2 |
| 故障码 | R10 / quant.batch_shared_scale（无硬件故障码） |
| 所属模块 | A.quant |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 须观测共享/增大scale造成的量化分辨率降低 |
| 预置条件 | profile=text_1024_batch8_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show quant.batch_shared_scale"`，待截图。
2. 【注入命令】保存 `dcat "inject quant.batch_shared_scale"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R11 / 11.faulty_requant_half

| 字段 | 内容 |
|---|---|
| 用例名称 | W8A8投影DynamicQuant/QMM输入 |
| 用例编号 | Q38-R11-R2 |
| 故障码 | R11 / 11.faulty_requant_half（无硬件故障码） |
| 所属模块 | A.quant |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 机理模拟，步骤顺序由负责人指定，黄区原件未保存 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 11.faulty_requant_half"`，待截图。
2. 【注入命令】保存 `dcat "inject 11.faulty_requant_half"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R12 / external.row12_lm_head_weight

| 字段 | 内容 |
|---|---|
| 用例名称 | lm_head词表权重行 |
| 用例编号 | Q38-R12-R2 |
| 故障码 | R12 / external.row12_lm_head_weight（无硬件故障码） |
| 所属模块 | W.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 已找回Token词表映射坍塌原文；按已批准lm_head v2改写指定权重行，不宣称复刻全部量化链。 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.row12_lm_head_weight"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row12_lm_head_weight"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R14 / external.row14_int8_token_post

| 字段 | 内容 |
|---|---|
| 用例名称 | full-attention的真实K/V cache |
| 用例编号 | Q38-R14-R2 |
| 故障码 | R14 / external.row14_int8_token_post（无硬件故障码） |
| 所属模块 | K.precision |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | KV持久性按请求/页代际恢复 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 业务连续，数值偏差；r2 实测审查通过，截图尚未开始 |

1. 【故障模式】保存 `dcat "show external.row14_int8_token_post"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row14_int8_token_post"`，待截图。
3. 【npu-smi info 校验】注入期间原件 SHA `5ed5e38da6fc54fb6c37cfca12770dafa908a512d343787f6574605dcd646b8e`；该时刻两卡 Health=OK，仅代表该瞬间的设备观察。
4. 【NPU slog】已核查本容器 device/plog 与 vLLM 日志；本用例完整执行时段内未检索到 WARNING/ERROR。整窗仍有启动警告和停机 AsyncLLM 错误原件，见 text3-final-02-container-logs.json；未验证宿主全局 slog，不宣称整个系统无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；最终B.1实测本排序题回答未变；原4题NLL/PPL精确匹配历史。不得冒称本题回答异常。。

原件审查：[text3-a2-review.json](text3-a2-review.json)。ΔNLL=-0.08012249440808956；PPL 比值=0.9230032767215296；非有限值=0。原 4 题与 r1 精确比较通过（容差 0）；两 rank hidden/logits 恢复精确，审计四项全零。

回答原件：

**baseline**

```text


1, 2, 3
```

**fault**

```text


1, 2, 3
```

**health**

```text


1, 2, 3
```

本项 NLL 下降，记录为数值偏差，不称为回答退化。

### R15 / 15.alias_detach

| 字段 | 内容 |
|---|---|
| 用例名称 | Attention预分配output视图 |
| 用例编号 | Q38-R15-R2 |
| 故障码 | R15 / 15.alias_detach（无硬件故障码） |
| 所属模块 | M.storage |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | ND别名断开现象；无私有格式触发条件 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 15.alias_detach"`，待截图。
2. 【注入命令】保存 `dcat "inject 15.alias_detach"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；别名断开有不确定性，保留真实命中与恢复；不要求fault数值重复。

### R16 / external.conv3d_compute_downcast

| 字段 | 内容 |
|---|---|
| 用例名称 | 视觉真实Conv3d输入/输出 |
| 用例编号 | Q38-R16-R2 |
| 故障码 | R16 / external.conv3d_compute_downcast（无硬件故障码） |
| 所属模块 | O.precision |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 低精度卷积重算需只读真实输入和权重；Conv2d原语不能直接套3D |
| 预置条件 | profile=vision_deterministic_64_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 业务连续，数值偏差；r2 原件审查通过，截图尚未开始 |

1. 【故障模式】保存 `dcat "show external.conv3d_compute_downcast"`，待截图。
2. 【注入命令】保存 `dcat "inject external.conv3d_compute_downcast"`，待截图。
3. 【npu-smi info 校验】注入期间原件 SHA `7c329c613b1cc8d8c305ad2de4bab4d96617fff30adff2545878fe0a80cf8713`，该时刻两卡 Health=OK。
4. 【NPU slog】已核查本容器 device/plog 与 vLLM 日志；本用例完整执行时段内未检索到 WARNING/ERROR。启动与停机日志中的警告/错误完整保留，见 visual-final-02-container-logs.json；未验证宿主全局 slog。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；需真实图片产品请求和视觉专用profile；当前三行文本演示不替代视觉实测。

审查：[visual-a2-review.json](visual-a2-review.json)。ΔNLL=0.04248735382765702，PPL 比值=1.0434028612378379，非有限值=0。本次短回答未改变；两 rank 的 hidden/logits 恢复精确，资源审计为零。

### R17 / 17.spatial_padding

| 字段 | 内容 |
|---|---|
| 用例名称 | 视觉真实Conv3d输入/输出 |
| 用例编号 | Q38-R17-R2 |
| 故障码 | R17 / 17.spatial_padding（无硬件故障码） |
| 所属模块 | O.param |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 仅空间位置/边界误差同类现象；不等价于ConvTranspose输出高度减2 |
| 预置条件 | profile=vision_deterministic_64_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 业务连续，数值偏差；r2 原件审查通过，截图尚未开始 |

1. 【故障模式】保存 `dcat "show 17.spatial_padding"`，待截图。
2. 【注入命令】保存 `dcat "inject 17.spatial_padding"`，待截图。
3. 【npu-smi info 校验】注入期间原件 SHA `2a16743ce3c4be4d55af31eade2126251a87675f4626db7fa3928cae8bd49008`，该时刻两卡 Health=OK。
4. 【NPU slog】已核查本容器 device/plog 与 vLLM 日志；本用例完整执行时段内未检索到 WARNING/ERROR。启动与停机日志中的警告/错误完整保留，见 visual-final-02-container-logs.json；未验证宿主全局 slog。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；需真实图片产品请求和视觉专用profile；当前三行文本演示不替代视觉实测。

审查：[visual-a2-review.json](visual-a2-review.json)。ΔNLL=0.3736204507051164，PPL 比值=1.4529855661396505，非有限值=0。本次短回答未改变；两 rank 的 hidden/logits 恢复精确，资源审计为零。

### R30-under4 / 18.variance_under4

| 字段 | 内容 |
|---|---|
| 用例名称 | 真实RMSNorm返回 |
| 用例编号 | Q38-R30-UNDER4-R2 |
| 故障码 | R30-under4 / 18.variance_under4（无硬件故障码） |
| 所属模块 | A.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 固定增益1/sqrt(k)的归一化输出代理；非INTraining训练方差实现 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 业务连续，推理结果异常；r2 实测审查通过，截图尚未开始 |

1. 【故障模式】保存 `dcat "show 18.variance_under4"`，待截图。
2. 【注入命令】保存 `dcat "inject 18.variance_under4"`，待截图。
3. 【npu-smi info 校验】注入期间原件 SHA `df18fb3d1dcb7de0e71a5badfef5be3fd568d8b1d4a7ea88f7f8f1038575dc85`；该时刻两卡 Health=OK，仅代表该瞬间的设备观察。
4. 【NPU slog】已核查本容器 device/plog 与 vLLM 日志；本用例完整执行时段内未检索到 WARNING/ERROR。整窗仍有启动警告和停机 AsyncLLM 错误原件，见 text3-final-02-container-logs.json；未验证宿主全局 slog，不宣称整个系统无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：推理异常与 NLL / PPL；最终B.1排序演示出现乱码，clean后回答精确恢复；原4题数值一致。。

原件审查：[text3-a2-review.json](text3-a2-review.json)。ΔNLL=10.041946491436876；PPL 比值=22970.050436518606；非有限值=0。原 4 题与 r1 精确比较通过（容差 0）；两 rank hidden/logits 恢复精确，审计四项全零。

回答原件：

**baseline**

```text


1, 2, 3
```

**fault**

```text
 …i�0</IYbr%/>\n} ?_8� a
uC>|�rary8
```

**health**

```text


1, 2, 3
```

### R19 / external.row19_bf16_reverse_splitk

| 字段 | 内容 |
|---|---|
| 用例名称 | 非量化词表投影 |
| 用例编号 | Q38-R19-R2 |
| 故障码 | R19 / external.row19_bf16_reverse_splitk（无硬件故障码） |
| 所属模块 | O.accumulate |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 有限微扰不证明累加顺序改变；实测变体单列 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.row19_bf16_reverse_splitk"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row19_bf16_reverse_splitk"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R20 / 20.buffer_substitute

| 字段 | 内容 |
|---|---|
| 用例名称 | DynamicQuant真实输入缓冲 |
| 用例编号 | Q38-R20-R2 |
| 故障码 | R20 / 20.buffer_substitute（无硬件故障码） |
| 所属模块 | M.storage |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 输入内容替换；不声称原kernel地址槽错误。降精度为另一能力 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 20.buffer_substitute"`，待截图。
2. 【注入命令】保存 `dcat "inject 20.buffer_substitute"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R21 / external.row21_param_perturb

| 字段 | 内容 |
|---|---|
| 用例名称 | 量化投影持久weight_scale |
| 用例编号 | Q38-R21-R2 |
| 故障码 | R21 / external.row21_param_perturb（无硬件故障码） |
| 所属模块 | W.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 若改weight/scale等持久参数必须v2，不能v1局部恢复 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.row21_param_perturb"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row21_param_perturb"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R22 / 22.wrong_row

| 字段 | 内容 |
|---|---|
| 用例名称 | 融合mRoPE的Q/K行 |
| 用例编号 | Q38-R22-R2 |
| 故障码 | R22 / 22.wrong_row（无硬件故障码） |
| 所属模块 | I.address |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 错位置行代理；核对真实rotary消费者 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 22.wrong_row"`，待截图。
2. 【注入命令】保存 `dcat "inject 22.wrong_row"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R23 / 39.output_proxy

| 字段 | 内容 |
|---|---|
| 用例名称 | 输出 +Inf（现象代理） |
| 用例编号 | Q38-R23-R2 |
| 故障码 | R23 / 39.output_proxy（无硬件故障码） |
| 所属模块 | O.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 有限值进入消费者前变 +Inf；现象代理，不复现 baddbmm 内部 FP16 溢出。NLL/PPL 不可定义 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 39.output_proxy"`，待截图。
2. 【注入命令】保存 `dcat "inject 39.output_proxy"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：非有限值与回答变化；+Inf 现象代理，NLL/PPL 不可定义。

### R24 / external.row24_exponential_noise

| 字段 | 内容 |
|---|---|
| 用例名称 | 采样器指数噪声除法 |
| 用例编号 | Q38-R24-R2 |
| 故障码 | R24 / external.row24_exponential_noise（无硬件故障码） |
| 所属模块 | R.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 修改真实采样噪声，采样除法读取后恢复 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.row24_exponential_noise"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row24_exponential_noise"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：采样变化；只改采样得分，模型NLL/PPL不变；报告采样概率与token，不能冒称logits故障。

### R26 / 26.fia_destination

| 字段 | 内容 |
|---|---|
| 用例名称 | FIA真实residual目的缓冲 |
| 用例编号 | Q38-R26-R2 |
| 故障码 | R26 / 26.fia_destination（无硬件故障码） |
| 所属模块 | M.storage |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 仅fia_destination；residual_stomp保持排除。 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 26.fia_destination"`，待截图。
2. 【注入命令】保存 `dcat "inject 26.fia_destination"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R27 / 15.alias_detach

| 字段 | 内容 |
|---|---|
| 用例名称 | Attention预分配output视图 |
| 用例编号 | Q38-R27-R2 |
| 故障码 | R27 / 15.alias_detach（无硬件故障码） |
| 所属模块 | M.storage |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | ND别名断开现象；无私有格式触发条件 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 15.alias_detach"`，待截图。
2. 【注入命令】保存 `dcat "inject 15.alias_detach"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R28 / 28.fia.query_partition_proxy

| 字段 | 内容 |
|---|---|
| 用例名称 | query 分块（现象代理） |
| 用例编号 | Q38-R28-R2 |
| 故障码 | R28 / 28.fia.query_partition_proxy（无硬件故障码） |
| 所属模块 | O.accumulate |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 合法query32分块引起累加/舍入差异的效果代理；不复刻B8内部切分、不宣称原根因。两行共用一机制。 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 28.fia.query_partition_proxy"`，待截图。
2. 【注入命令】保存 `dcat "inject 28.fia.query_partition_proxy"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R30 / 18.variance_over4

| 字段 | 内容 |
|---|---|
| 用例名称 | RMSNorm 方差变化（现象代理） |
| 用例编号 | Q38-R30-R2 |
| 故障码 | R30 / 18.variance_over4（无硬件故障码） |
| 所属模块 | A.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 固定增益1/sqrt(k)的归一化输出代理；非INTraining训练方差实现 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 18.variance_over4"`，待截图。
2. 【注入命令】保存 `dcat "inject 18.variance_over4"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R31 / 31.scale_transfer_break

| 字段 | 内容 |
|---|---|
| 用例名称 | 量化投影scale或反量化重算边界 |
| 用例编号 | Q38-R31-R2 |
| 故障码 | R31 / 31.scale_transfer_break（无硬件故障码） |
| 所属模块 | A.quant |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 与黄区重量化能力合并，按命名变体登记 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 31.scale_transfer_break"`，待截图。
2. 【注入命令】保存 `dcat "inject 31.scale_transfer_break"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R32 / 32.conv3d_input_e4m3range_fakequant

| 字段 | 内容 |
|---|---|
| 用例名称 | 视觉真实Conv3d输入/输出 |
| 用例编号 | Q38-R32-R2 |
| 故障码 | R32 / 32.conv3d_input_e4m3range_fakequant（无硬件故障码） |
| 所属模块 | A.precision |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | FP8 E4M3 数值范围的 per-tensor 对称均匀伪量化，不是 FP8 dtype，也不是原生 FP8 算子 |
| 预置条件 | profile=vision_deterministic_64_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 业务连续，数值偏差；r2 原件审查通过，截图尚未开始 |

1. 【故障模式】保存 `dcat "show 32.conv3d_input_e4m3range_fakequant"`，待截图。
2. 【注入命令】保存 `dcat "inject 32.conv3d_input_e4m3range_fakequant"`，待截图。
3. 【npu-smi info 校验】注入期间原件 SHA `09758ead5ca0fff91b5fd9ab687d46ac060aea464a65dcdce20170d603c477fe`，该时刻两卡 Health=OK。
4. 【NPU slog】已核查本容器 device/plog 与 vLLM 日志；本用例完整执行时段内未检索到 WARNING/ERROR。启动与停机日志中的警告/错误完整保留，见 visual-final-02-container-logs.json；未验证宿主全局 slog。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；需真实图片产品请求和视觉专用profile；当前三行文本演示不替代视觉实测。

审查：[visual-a2-review.json](visual-a2-review.json)。ΔNLL=0.15945666752266704，PPL 比值=1.1728734376079084，非有限值=0。本次短回答未改变；两 rank 的 hidden/logits 恢复精确，资源审计为零。

### R35 / 28.fia.query_partition_proxy

| 字段 | 内容 |
|---|---|
| 用例名称 | query 分块（现象代理） |
| 用例编号 | Q38-R35-R2 |
| 故障码 | R35 / 28.fia.query_partition_proxy（无硬件故障码） |
| 所属模块 | O.accumulate |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 合法query32分块引起累加/舍入差异的效果代理；不复刻B8内部切分、不宣称原根因。两行共用一机制。 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 28.fia.query_partition_proxy"`，待截图。
2. 【注入命令】保存 `dcat "inject 28.fia.query_partition_proxy"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R37 / external.row37_rounding_trunc

| 字段 | 内容 |
|---|---|
| 用例名称 | W8A8投影DynamicQuant/QMM输入 |
| 用例编号 | Q38-R37-R2 |
| 故障码 | R37 / external.row37_rounding_trunc（无硬件故障码） |
| 所属模块 | A.quant |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 固定输入与scale，仅改变局部舍入，不全局替换torch.round |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.row37_rounding_trunc"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row37_rounding_trunc"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

### R38 / external.row38_entry_int8

| 字段 | 内容 |
|---|---|
| 用例名称 | TP通信入口 |
| 用例编号 | Q38-R38-R2 |
| 故障码 | R38 / external.row38_entry_int8（无硬件故障码） |
| 所属模块 | C.comm |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 独立HCCL通道；引用黄区结论 |
| 预置条件 | profile=text_1024_tokens16；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.row38_entry_int8"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row38_entry_int8"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；需通信profile及16-token测量，当前文本演示不授予通信扩展测量资格。

### R39 / 39.matmul_range

| 字段 | 内容 |
|---|---|
| 用例名称 | 数值偏差（有限值重算） |
| 用例编号 | Q38-R39-R2 |
| 故障码 | R39 / 39.matmul_range（无硬件故障码） |
| 所属模块 | O.accumulate |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 局部列有限值重算产生数值偏差，拒绝非有限结果；不复现溢出产生 NaN/Inf |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 39.matmul_range"`，待截图。
2. 【注入命令】保存 `dcat "inject 39.matmul_range"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：数值偏差；比较有限值重算的 NLL/PPL 与完整 logits，不要求 NaN/Inf。

### R40 / external.row40_in_block

| 字段 | 内容 |
|---|---|
| 用例名称 | full-attention的真实K/V cache |
| 用例编号 | Q38-R40-R2 |
| 故障码 | R40 / external.row40_in_block（无硬件故障码） |
| 所属模块 | K.address |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 污染在请求后续token生效，释放/重建边界恢复 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show external.row40_in_block"`，待截图。
2. 【注入命令】保存 `dcat "inject external.row40_in_block"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：非有限值与回答变化；保留非有限值数量及位置；NLL/PPL不可定义时写null，不造有限指标。

### R41 / 41.tail_column

| 字段 | 内容 |
|---|---|
| 用例名称 | 真实KV写入区域 |
| 用例编号 | Q38-R41-R2 |
| 故障码 | R41 / 41.tail_column（无硬件故障码） |
| 所属模块 | K.storage |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 负责人本轮明确映射41.tail_column；旧台账41→20作废。 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 见下列七项；待真实原件补入 |
| 测试结果 | 未验证 |

1. 【故障模式】保存 `dcat "show 41.tail_column"`，待截图。
2. 【注入命令】保存 `dcat "inject 41.tail_column"`，待截图。
3. 【npu-smi info 校验】待注入期间实测，不能以启动前 Health=OK 代替。
4. 【NPU slog】待按本项起止时间核对；不预填“无相关错误”。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线/故障/健康回答、测量 JSON、NLL/PPL 摘要和 clean/audit 原件。展示依据：NLL / PPL；用原4题完整logits逐位置比较，避免把短回答差异等同答错。

## 2.2 疑问点与限制

| 问题 | 当前事实与处理 |
|---|---|
| B.1 视觉技术模板 | 文本实例没有视觉塔，Conv3d.forward 与实际 forward_oot 绑定不一致；r2 改为真实视觉实例采集，九项效果/clean/audit 待重测。 |
| row40 非有限值 | 注入可能导致概率 JSON 序列化失败，按真实请求失败/非有限 logits 记录，不能伪造文本或 PPL。 |
| 分段 prefill | 长输入可能触发既有守卫；按实际拒绝及恢复记录，不扩大资格。 |
| 生成速度 | 历史注入窗口约 0.3–0.4 token/s，属于注入及采集工具开销，不能当成故障效果；本轮附实际时间。 |
| 特殊 profile | B8、8K、通信当前无 NLL/PPL 测量，明确记“不支持”，不得套用文本结果。 |
| 设备监控 | 数值故障可能不出现设备硬件告警；必须以每项注入时段的 npu-smi/slog 证明，不能由预期代替观察。 |
| curl 显示 | 截图使用标准 JSON，请按 manual/ 执行；不发送 Accept: text/plain。自动演练历史原件和脚本保持不变，不作为截图命令。 |

### 当前使用约束与待补验证

1. 注入时已观察到约 0.3–0.4 token/秒，属于工具开销；不同机制和请求不保证相同速度，不作为故障效果或门禁。v1.1 单列性能测量与优化，保留消费者及恢复检查。
2. 长输入/分段 prefill：夜间普通路径与通信出现 PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，EngineCore 退出，恢复未证明。第四窗口归档 SHA `d4f7238781897e7c1d2e3279f74aaf6c0a000fafc8bad6a228bf9a87f4bd92ae`；通信第22窗口 SHA `70a5d3e7b72b85a6909a95fe06d5abe84577c277896fc0b0325da69666855d38`。原日志、审查副本及 SHA 在 boundary-evidence/index.json。属于历史扩大范围观察，不计入 r2 新资格。
3. 持久类快照增长：历史 row14 256-token 场景每 rank 8079642 / 8078948 字节，recommended_additional_requests_before_clean=0；当时 clean、恢复通过。宿主回包有界与 Worker→Host 快照增长是两个边界。及时 clean，不宣称内存固定；分页和容量管理放 v1.1。
4. 一次完整 dcat "list fault" 曾超过 60 秒；这是查询开销，不是故障效果。v1.1 单列测量与优化。
5. max_tokens=1–3 时仍带 min_tokens=4，可能被底层拒绝；此为源码确认的冲突，具体退出表现本轮未增测。r2 只写明建议4–64及机制范围，不改行为。
6. B8 曾因只传一条金丝雀在两个 rank attach 时 exit4。仅修改 serving_start.py 与 qwen38/bootstrap.py，传完整真实 token 组并串行 B1 金丝雀；业务八题仍一次提交，Worker 门禁不变。修复后正式 dcat 入口 B8 已通过；7/14/30/40、视觉九项及8K/通信均按新 wheel 身份复测，最终结果以发行回执为准。
7. 绕过宿主向普通机制发送两个并发请求，可能触发 Worker require 导致请求失败或引擎退出（源码推断，待专门实测）。截图全部完成后在独立实例测，不在截图服务测试；失败按真实恢复证据处理，不能先标记可软跳过。

## 库行 18 补充：18.api_half

已有 P5-B 正式通过记录；r3 截图实跑待完成。不得把库行 30 的乱码或 NLL/PPL 数值写入本项。手动命令见 manual/row18.md。
