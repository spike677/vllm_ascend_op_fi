> 行号勘误（2026-12-04）：原“18 / variance_under4”演示归库行 30；库行 18 为 api_half。原件路径和 SHA 不变，已发布副本见勘误索引。

# 推理计算故障测试报告（B.1-r2 实测记录）

本报告环境统称“测试验收环境”。仅使用本次最终测量 wheel 的实机原件填写，未完成项保留未验证。截图尚未开始。

## 1.1 测试目的

验证 DemonCAT 将指定数值故障注入真实推理的能力，比较回答、NLL/PPL 与非有限值，检查设备监控及日志可见性，并验证 clean 后的推理、区域字节与资源恢复。这里的故障码是库行号和机制名，不是硬件故障码。

## 1.2 基本信息

本次已审查窗口起止（北京时间）：2026-12-04T13:39:57.716137+08:00 至 2026-12-04T14:29:36.501556+08:00。测试执行：Codex；负责人审阅、截图另行进行。工具：B.1-r2 被测安装包、dcat 模拟入口（命令格式与现场 ELF 一致）、可选 dcatpfi-effect。具体制品 SHA 见下表；发行标签和提交以最终交付索引为准。

| 制品 | 实际 SHA / 提交 |
|---|---|
| 三个产品 wheel 源码 | `ee95b4f0b8255f7b2e8d10517f80788f5bc95cb6` |
| 可选测量包源码 | `78cc352de54c1276678532fc87b356e87c9ea088` |
| wheels/demoncat_fault39_core-0.3.0rc8-py3-none-any.whl | `ee126c338b345d8fd5cff6f908f09f208662737693f1fdeab4b1eabf4cc08e63` |
| wheels/demoncat_worker_extension-0.3.0rc8-py3-none-any.whl | `442ef559098891fc3329d5f811ea60b6b7975f376f5d78e2e2b1caf7a9dbd0c4` |
| wheels/demoncatpfi-0.4.0rc8-py3-none-any.whl | `9695db226fe24187dd0c9d31254e955a8955280e8cf7e010e06b1aa5294860e3` |
| dcatpfi_effect-0.1.0rc1-py3-none-any.whl | `a9b8a5e87ca63dd9bd99f4eed25334d30cdf6f61d522fe518b97d2d083e387df` |
| libblue_hccl_quant.so | `e8180591ab91cf848b000636bda6b29e18bd2ebb9341b1dacc21a29573c90e11` |
| libdcat_postwrite.so | `d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274` |
| libhccl_observe.so | `dad469b5588a9f44f0709e2c21a7414c51232e973c52bccbc3acb333e9b61676` |

## 1.3 环境与流程

环境原件采集时间：2026-12-04 11:31:45（北京时间）。命令、退出码及 stdout/stderr SHA 见 [环境清单](environment/manifest.json)。

| 项目 | 实测值 |
|---|---|
| 服务器 | Huawei TaiShan 200 (Model 2280) |
| CPU | Kunpeng-920，2 socket，共 128 核，aarch64 |
| 内存 | 410015760384 字节 |
| 磁盘 | 两块 MR9440-8i，各 1199705161728 字节；挂载分区见 lsblk 原件 |
| 操作系统 | openEuler 20.03 (LTS-SP3) |
| BIOS | 6.58（dmidecode 原件） |
| 内存规格 | 实际已安装 DIMM 为 32 GB DDR4、2933 MT/s；槽位与数量见 dmidecode 原件 |
| 内核 | 4.19.90-2112.8.0.0131.oe1.aarch64 |
| NPU | 物理卡 2、5，Ascend 910B4，各 32768 MiB HBM |
| 固件 | 7.8.0.5.201（version.info 实测） |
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


补充说明：测试参与人员的工号、散热方式和独立管理节点参数未提供或未观测，未推测填写。网卡与管理接口详见 `environment/interfaces.stdout`；本次使用单节点本地回环控制，不验证跨节点业务网络。

## 2.1 分类结果

| 类别 | 行数 | 实测分类（按逐行原件汇总） |
|---|---:|---|
| 量化与精度 | 7 | 未验证：7 |
| 激活与权重扰动 | 3 | 业务连续，数值偏差（NLL/PPL 变化）：1；未验证：2 |
| 归一化 | 2 | 业务连续，数值偏差（NLL/PPL 变化）：1；未验证：1 |
| 注意力与位置编码 | 4 | 未验证：4 |
| MatMul | 4 | 未验证：4 |
| 视觉计算 | 3 | 业务连续，数值偏差（NLL/PPL 变化）：3 |
| 索引与视图别名 | 3 | 未验证：3 |
| KV 计算与存储 | 3 | 业务连续，数值偏差（NLL/PPL 变化）：1；业务连续，推理结果异常（非有限 logits）：1；未验证：1 |
| 采样 | 1 | 未验证：1 |
| 通信 | 1 | 未验证：1 |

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show external.row2_faulty_requant"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject external.row2_faulty_requant"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 3.act_fn_output_mantissa3_round"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 3.act_fn_output_mantissa3_round"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show external.row6_rope_clip4096"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject external.row6_rope_clip4096"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

### R07 / external.module_input_gain

| 字段 | 内容 |
|---|---|
| 用例名称 | 投影模块输入 |
| 用例编号 | Q38-R07-R2 |
| 故障码 | R07 / external.module_input_gain（无硬件故障码） |
| 所属模块 | A.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 现象：贡献丢失；dense模型无MoE超容量 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 业务连续，数值偏差（NLL/PPL 变化） |

1. 【故障模式】`dcat "show external.module_input_gain"` 已执行，原件 SHA `1cbca52fc613e4b5b6ec7d4d2f901a2a436b40301c39870332b67f57b1229d73`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.module_input_gain"` 已执行，SHA `0d51b7610675e945d8569709584d4155c4619f3dfbcf2be2f49eb5e99e27d472`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `0afcd1e320ae10a24ac29b9a35345750ee471e274fab2ee95e5b2ed95dd12a61`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `text3-final-v2-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T05:54:41.749382+00:00 至 2026-12-04T05:58:50.908027+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

基线回答（原文）

```text


1, 2, 3
```

故障回答（原文）

```text


1, 2, 3
```

关闭后回答（原文）

```text


1, 2, 3
```

同前缀、原四题的测量摘要：

```text
基线 NLL : 1.3641395373983838
故障 NLL : 1.3927637488507145
ΔNLL : 0.02862421145233061
基线 PPL : 3.9123551679251363
故障 PPL : 4.0259614376796025
PPL 比值 : 1.029037821178877
非有限值数量 : 0
```

NLL 降低不称为退化；数值偏差与最终答错分别判断。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show external.quant_result_saturation"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject external.quant_result_saturation"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show quant.batch_shared_scale"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject quant.batch_shared_scale"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 11.faulty_requant_half"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 11.faulty_requant_half"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show external.row12_lm_head_weight"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject external.row12_lm_head_weight"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 业务连续，数值偏差（NLL/PPL 变化） |

1. 【故障模式】`dcat "show external.row14_int8_token_post"` 已执行，原件 SHA `a9808eeec3e3d9067f7ce58419bc517c6ac1548cbe5744fdc044a114c820b9af`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.row14_int8_token_post"` 已执行，SHA `2817ce703054f12f3e083bff65cd8c10d2326d919efe4fa071f91cca0d4efb21`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `2103fe63b1ebad2f7a473e6ed3a73e0f7ddf9303ed29e4b90657cbbe5f37f52f`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `text3-final-v2-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T05:58:50.991237+00:00 至 2026-12-04T06:02:43.448895+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

基线回答（原文）

```text


1, 2, 3
```

故障回答（原文）

```text


1, 2, 3
```

关闭后回答（原文）

```text


1, 2, 3
```

同前缀、原四题的测量摘要：

```text
基线 NLL : 0.7112011339705742
故障 NLL : 0.6310786395624847
ΔNLL : -0.08012249440808956
基线 PPL : 2.0364358224737877
故障 PPL : 1.8796369369764094
PPL 比值 : 0.9230032767215296
非有限值数量 : 0
```

NLL 降低不称为退化；数值偏差与最终答错分别判断。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 15.alias_detach"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 15.alias_detach"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 业务连续，数值偏差（NLL/PPL 变化） |

1. 【故障模式】`dcat "show external.conv3d_compute_downcast"` 已执行，原件 SHA `033da1d8a4fb25fbbf04646c883014b1a9cc7a14750d3fe4e764f3908938f142`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.conv3d_compute_downcast"` 已执行，SHA `ccc8627b9a9348c614a48d146a2f6105b596a200cfe1fc5749d0d9a29ecfe03c`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `c7ccb570de1f8aadb88bfd6462dc4f125c5277c1588c15f773e346e66f515009`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `visual-final-v2-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T06:24:12.709891+00:00 至 2026-12-04T06:25:56.897250+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

基线回答（原文）

```text
The user wants a
```

故障回答（原文）

```text
The user wants a
```

关闭后回答（原文）

```text
The user wants a
```

同前缀、原四题的测量摘要：

```text
基线 NLL : 0.0933712338877925
故障 NLL : 0.13585858771544954
ΔNLL : 0.04248735382765702
基线 PPL : 1.0978692258872527
故障 PPL : 1.1455198915557296
PPL 比值 : 1.0434028612378379
非有限值数量 : 0
```

NLL 降低不称为退化；数值偏差与最终答错分别判断。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 业务连续，数值偏差（NLL/PPL 变化） |

1. 【故障模式】`dcat "show 17.spatial_padding"` 已执行，原件 SHA `9439aef72f6d13b1ecd0991416a1f8d599995c77a3a64705c2c1f3989f8fa596`；截图待负责人确认。
2. 【注入命令】`dcat "inject 17.spatial_padding"` 已执行，SHA `c8845a95d7f37716a08d5b8a3bf5c703d941a3b4fd71c9c81382f7fc10d1bd7e`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `82b8e6a04916104256baed4374336d97c2279069caa5c755cfd8665d76a5facd`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `visual-final-v2-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T06:13:22.964490+00:00 至 2026-12-04T06:15:11.119546+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

基线回答（原文）

```text
The user wants a
```

故障回答（原文）

```text
The user wants a
```

关闭后回答（原文）

```text
The user wants a
```

同前缀、原四题的测量摘要：

```text
基线 NLL : 0.0933712338877925
故障 NLL : 0.4669916845929089
ΔNLL : 0.3736204507051164
基线 PPL : 1.0978692258872527
故障 PPL : 1.5951881387230895
PPL 比值 : 1.4529855661396505
非有限值数量 : 0
```

NLL 降低不称为退化；数值偏差与最终答错分别判断。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 业务连续，数值偏差（NLL/PPL 变化） |

1. 【故障模式】`dcat "show 18.variance_under4"` 已执行，原件 SHA `d357fcbec81e0d5a6333e0ea7f864110e14fabef65a71bbe72450b8f4705ef0d`；截图待负责人确认。
2. 【注入命令】`dcat "inject 18.variance_under4"` 已执行，SHA `481a9490318400e5382c3a90d4c7e2cb0bb2bb5cc13dc4e439af3d49b40aa19f`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `1a0e6103c608b937f1316645e65f05f0159f2a96542b776a986554b804cd05a4`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `text3-final-v2-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T06:02:43.570090+00:00 至 2026-12-04T06:05:57.826179+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

基线回答（原文）

```text


1, 2, 3
```

故障回答（原文）

```text
 …i�0</IYbr%/>\n} ?_8� a
uC>|�rary8
```

关闭后回答（原文）

```text


1, 2, 3
```

同前缀、原四题的测量摘要：

```text
基线 NLL : 1.3641395373983838
故障 NLL : 11.40608602883526
ΔNLL : 10.041946491436876
基线 PPL : 3.9123551679251363
故障 PPL : 89866.99553281456
PPL 比值 : 22970.050436518606
非有限值数量 : 0
```

NLL 降低不称为退化；数值偏差与最终答错分别判断。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show external.row19_bf16_reverse_splitk"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject external.row19_bf16_reverse_splitk"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 20.buffer_substitute"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 20.buffer_substitute"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show external.row21_param_perturb"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject external.row21_param_perturb"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 22.wrong_row"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 22.wrong_row"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

### R23 / 39.output_proxy

| 字段 | 内容 |
|---|---|
| 用例名称 | 投影BF16 ND输出 |
| 用例编号 | Q38-R23-R2 |
| 故障码 | R23 / 39.output_proxy（无硬件故障码） |
| 所属模块 | O.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 有限值进入消费者前变Inf；不复现baddbmm内部FP16溢出 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 39.output_proxy"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 39.output_proxy"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show external.row24_exponential_noise"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject external.row24_exponential_noise"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 26.fia_destination"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 26.fia_destination"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 15.alias_detach"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 15.alias_detach"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

### R28 / 28.fia.query_partition_proxy

| 字段 | 内容 |
|---|---|
| 用例名称 | full-attention query分区 |
| 用例编号 | Q38-R28-R2 |
| 故障码 | R28 / 28.fia.query_partition_proxy（无硬件故障码） |
| 所属模块 | O.accumulate |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 合法query32分块引起累加/舍入差异的效果代理；不复刻B8内部切分、不宣称原根因。两行共用一机制。 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 28.fia.query_partition_proxy"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 28.fia.query_partition_proxy"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

### R30 / 18.variance_over4

| 字段 | 内容 |
|---|---|
| 用例名称 | 真实RMSNorm返回 |
| 用例编号 | Q38-R30-R2 |
| 故障码 | R30 / 18.variance_over4（无硬件故障码） |
| 所属模块 | A.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 固定增益1/sqrt(k)的归一化输出代理；非INTraining训练方差实现 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 18.variance_over4"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 18.variance_over4"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 31.scale_transfer_break"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 31.scale_transfer_break"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 业务连续，数值偏差（NLL/PPL 变化） |

1. 【故障模式】`dcat "show 32.conv3d_input_e4m3range_fakequant"` 已执行，原件 SHA `f5d6683a210c65b33fc7fbaad6d34e711b1e3a70ecb02441aa7d9f20ea17725d`；截图待负责人确认。
2. 【注入命令】`dcat "inject 32.conv3d_input_e4m3range_fakequant"` 已执行，SHA `51d6b072eb463869224e3105c79fc46acdfb176ac574246bdef66a56cd05ffc3`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `01b7bc8294ff47adf9c2b3b1047a155eb1ec9bf3df9b9f8ca3cd177d2c02567f`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `visual-final-v2-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T06:22:24.127054+00:00 至 2026-12-04T06:24:12.624206+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

基线回答（原文）

```text
The user wants a
```

故障回答（原文）

```text
The user wants a
```

关闭后回答（原文）

```text
The user wants a
```

同前缀、原四题的测量摘要：

```text
基线 NLL : 0.0933712338877925
故障 NLL : 0.2528279014104595
ΔNLL : 0.15945666752266704
基线 PPL : 1.0978692258872527
故障 PPL : 1.287661653010315
PPL 比值 : 1.1728734376079084
非有限值数量 : 0
```

NLL 降低不称为退化；数值偏差与最终答错分别判断。

### R35 / 28.fia.query_partition_proxy

| 字段 | 内容 |
|---|---|
| 用例名称 | full-attention query分区 |
| 用例编号 | Q38-R35-R2 |
| 故障码 | R35 / 28.fia.query_partition_proxy（无硬件故障码） |
| 所属模块 | O.accumulate |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 合法query32分块引起累加/舍入差异的效果代理；不复刻B8内部切分、不宣称原根因。两行共用一机制。 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 28.fia.query_partition_proxy"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 28.fia.query_partition_proxy"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show external.row37_rounding_trunc"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject external.row37_rounding_trunc"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show external.row38_entry_int8"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject external.row38_entry_int8"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

### R39 / 39.matmul_range

| 字段 | 内容 |
|---|---|
| 用例名称 | 投影累加输出 |
| 用例编号 | Q38-R39-R2 |
| 故障码 | R39 / 39.matmul_range（无硬件故障码） |
| 所属模块 | O.accumulate |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 需真实非有限结果才覆盖溢出；有限误差只能说明精度损失 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 39.matmul_range"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 39.matmul_range"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 业务连续，推理结果异常（非有限 logits） |

1. 【故障模式】`dcat "show external.row40_in_block"` 已执行，原件 SHA `187b5b73738227d8817bbac5ee72509c31208c858c842eba4b5bfe78d9640664`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.row40_in_block"` 已执行，SHA `d341b0d3649c6de1e0c974701897f6bbed8077acc94f0d690968f0f57310c3ca`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `d13f92bf9aeff28cb3892d2f5249cabb5bf1f836390c44a045843c3d13cdd57d`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `row40-a2-review-v2.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T05:44:28.611354+00:00 至 2026-12-04T05:48:28.661300+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

基线回答（原文）

```text


1, 
```

故障回答（原文）

```text


!!!
```

关闭后回答（原文）

```text


1, 
```

同前缀、原四题的测量摘要：

```text
基线 NLL : N/A
故障 NLL : N/A
ΔNLL : N/A
基线 PPL : N/A
故障 PPL : N/A
PPL 比值 : N/A
非有限值数量 : 5959680
原因 : NONFINITE_FAULT_LOGITS
```

NLL 降低不称为退化；数值偏差与最终答错分别判断。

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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证 |

1. 【故障模式】`dcat "show 41.tail_column"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 41.tail_column"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

## 2.2 疑问点与限制

| 问题 | 当前事实与处理 |
|---|---|
| B.1 视觉技术模板 | 文本实例没有视觉塔，Conv3d.forward 与实际 forward_oot 绑定不一致；r2 改为真实视觉实例采集，九项效果/clean/audit 以最终测量 wheel 的本次原件为准。 |
| row40 非有限值 | 注入可能导致概率 JSON 序列化失败，首次测量因未使用的 API logprobs 含 NaN 而序列化失败，已保留失败原件；新测量包不请求 API logprobs，完整 Worker logits 与算法不变。最终表现按本次实测记录，不能伪造文本或 PPL。 |
| 分段 prefill | 长输入可能触发既有守卫；按实际拒绝及恢复记录，不扩大资格。 |
| 生成速度 | 历史注入窗口约 0.3–0.4 token/s，属于注入及采集工具开销，不能当成故障效果；本轮附实际时间。 |
| 特殊 profile | B8、8K、通信当前无 NLL/PPL 测量，明确记“不支持”，不得套用文本结果。 |
| 设备监控 | 数值故障可能不出现设备硬件告警；必须以每项注入时段的 npu-smi/slog 证明，不能由预期代替观察。 |
| curl 显示 | OpenAI 默认响应仍是 JSON；演示宿主提供 Accept: text/plain 内容协商，只显示回答文本，采样与原始 JSON 保存不变。 |

## 库行 18 补充：18.api_half

已有 P5-B 正式通过记录；r3 截图实跑待完成。不得把库行 30 的乱码或 NLL/PPL 数值写入本项。手动命令见 manual/row18.md。
