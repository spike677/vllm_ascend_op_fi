> 行号勘误（2026-12-04）：原“18 / variance_under4”演示归库行 30；库行 18 为 api_half。原件路径和 SHA 不变，已发布副本见勘误索引。

# 推理计算故障测试报告（B.1-r2 实测记录）

本报告环境统称“测试验收环境”。仅使用本次最终测量 wheel 的实机原件填写，未完成项保留未验证。截图尚未开始。

## 1.1 测试目的

验证 DemonCAT 将指定数值故障注入真实推理的能力，比较回答、NLL/PPL 与非有限值，检查设备监控及日志可见性，并验证 clean 后的推理、区域字节与资源恢复。这里的故障码是库行号和机制名，不是硬件故障码。

## 1.2 基本信息

本次已审查窗口起止（北京时间）：2026-12-04T15:09:15.573449+08:00 至 2026-12-04T16:16:35.303887+08:00。测试执行：Codex；负责人审阅、截图另行进行。工具：B.1-r2 被测安装包、dcat 模拟入口（命令格式与现场 ELF 一致）、可选 dcatpfi-effect。具体制品 SHA 见下表；发行标签和提交以最终交付索引为准。

| 制品 | 实际 SHA / 提交 |
|---|---|
| 三个产品 wheel 源码 | `8d8a378b81395a0d82e7151fc2a1cfe0f90be634` |
| 可选测量包源码 | `78cc352de54c1276678532fc87b356e87c9ea088` |
| wheels/demoncat_fault39_core-0.3.0rc8-py3-none-any.whl | `f07e7a098173d9f88027e623591edecba27e2260f4b976ff4b601976cb4e3a01` |
| wheels/demoncat_worker_extension-0.3.0rc8-py3-none-any.whl | `90008bb5d3240adff27240add8c5c2d7d3e3665ee8d81aa77ffc958bc64bcf70` |
| wheels/demoncatpfi-0.4.0rc8-py3-none-any.whl | `ac759e943b1656bdb0012794da1637d83b75a227ab3d516b55ac939f635d2d0d` |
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

### 实际推理入口及截图约束

请求经测试宿主持锁转发，一次只处理一个。只接受 temperature/seed/max_tokens/logprobs，HTTP max_tokens 范围 1–64，默认 temperature=0、seed=42；max_tokens≤4 时保留 ignore_eos=True 和 min_tokens=4。视觉请求固定附带经过 SHA 核对的一张图片。B8 是一次请求带八个 prompt，不是独立客户端并发。截图命令使用标准 JSON，现有 text/plain 自动演练原件不改写。



补充说明：测试参与人员的工号、散热方式和独立管理节点参数未提供或未观测，未推测填写。网卡与管理接口详见 `environment/interfaces.stdout`；本次使用单节点本地回环控制，不验证跨节点业务网络。

## 2.1 分类结果

| 类别 | 行数 | 实测分类（按逐行原件汇总） |
|---|---:|---|
| 量化与精度 | 7 | 未验证（待负责人手动实跑）：6；业务连续，回答变化（是否答错需逐题审阅）：1 |
| 激活与权重扰动 | 3 | 业务连续，数值偏差（NLL/PPL 变化）：1；未验证（待负责人手动实跑）：2 |
| 归一化 | 2 | 业务连续，数值偏差（NLL/PPL 变化）：1；未验证（待负责人手动实跑）：1 |
| 注意力与位置编码 | 4 | 业务连续，回答变化（是否答错需逐题审阅）：1；未验证（待负责人手动实跑）：3 |
| MatMul | 4 | 未验证（待负责人手动实跑）：4 |
| 视觉计算 | 3 | 业务连续，数值偏差（NLL/PPL 变化）：3 |
| 索引与视图别名 | 3 | 未验证（待负责人手动实跑）：3 |
| KV 计算与存储 | 3 | 业务连续，数值偏差（NLL/PPL 变化）：1；业务连续，推理结果异常（非有限 logits）：1；未验证（待负责人手动实跑）：1 |
| 采样 | 1 | 未验证（待负责人手动实跑）：1 |
| 通信 | 1 | 已注入并恢复；当前短回答未显示变化，效果待扩展观察：1 |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 业务连续，回答变化（是否答错需逐题审阅） |

1. 【故障模式】`dcat "show external.row6_rope_clip4096"` 已执行，原件 SHA `d715091d1578dc422f51f4a49608aad8fad0e81bc1efbc97b294ed59961e448c`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.row6_rope_clip4096"` 已执行，SHA `d8497fe8b045f6d7531977335bb35960241f3295dc1bf3411bb18fdb0d66e927`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `39ce62de8671e5696537620cbf2e5aac2c01c936ae87223477e57088d4c299af`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `8k-batchfixed-final-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T07:22:08.212706+00:00 至 2026-12-04T07:23:13.496850+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

基线回答（原文）

```text
 of the sequence contains
```

故障回答（原文）

```text
 Please read the


```

关闭后回答（原文）

```text
 of the sequence contains
```

本 profile 当前不支持 NLL/PPL 测量，不借用文本 profile 的指标。

逐请求对齐（choice index，JSON 转义保留原文换行）：

| index | 基线 | 故障 | 恢复 | 恢复精确 |
|---|---|---|---|---|
| 0 | " of the sequence contains" | " Please read the\n\n" | " of the sequence contains" | True |

4608 个输入 token，tokenizer 原件、服务端 usage、实际位置阈值及逐 rank 恢复事件见 special-profiles-evidence.json。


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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 现象代理；业务连续，数值偏差（NLL/PPL 变化） |

1. 【故障模式】`dcat "show external.module_input_gain"` 已执行，原件 SHA `8be45ca002b31daefc07de97cf040b605099dfd25dc87044f3515b00101a9789`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.module_input_gain"` 已执行，SHA `12db12c54a7a6f7d4d09d35042d758b824c150cf82c741dda4109faad24ce050`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `f1199f8a3630d65dc63cf2b2d09c553cf0db40c1a226b1529c59d00b29b5f2a8`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `text3-bf-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T07:36:02.804859+00:00 至 2026-12-04T07:40:20.760833+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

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

三阶段演示回答也与 r1 原件逐字节一致；此项之外另有原四题 hidden/logits 与测量精确对照。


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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 业务连续，回答变化（是否答错需逐题审阅） |

1. 【故障模式】`dcat "show quant.batch_shared_scale"` 已执行，原件 SHA `55b3bb39bda24782a476a44bdfb4f3de6da25be70f0476e76e35420823bb6215`；截图待负责人确认。
2. 【注入命令】`dcat "inject quant.batch_shared_scale"` 已执行，SHA `18b4bb4f64381feef7bbc1d7c7e9bf6a3cafd151bf1eadab97b57dee543542d9`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `b9efbe3f048a3d4c42336522dd417ca73e410b12fb8504b936b1b6df65099a1e`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `batch-fixed-final-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T07:14:00.355317+00:00 至 2026-12-04T07:16:39.277711+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

基线回答（原文）

```text


4

How


1, 


18




tac

#


8

Wait


8

Wait


8

Wait


9

Wait
```

故障回答（原文）

```text


4

What


1, 


18




tac

**


16 is


18 is


8

Wait


9

Wait
```

关闭后回答（原文）

```text


4

How


1, 


18




tac

#


8

Wait


8

Wait


8

Wait


9

Wait
```

本 profile 当前不支持 NLL/PPL 测量，不借用文本 profile 的指标。

逐请求对齐（choice index，JSON 转义保留原文换行）：

| index | 基线 | 故障 | 恢复 | 恢复精确 |
|---|---|---|---|---|
| 0 | "\n\n4\n\nHow" | "\n\n4\n\nWhat" | "\n\n4\n\nHow" | True |
| 1 | "\n\n1, " | "\n\n1, " | "\n\n1, " | True |
| 2 | "\n\n18\n\n" | "\n\n18\n\n" | "\n\n18\n\n" | True |
| 3 | "\n\ntac\n\n#" | "\n\ntac\n\n**" | "\n\ntac\n\n#" | True |
| 4 | "\n\n8\n\nWait" | "\n\n16 is" | "\n\n8\n\nWait" | True |
| 5 | "\n\n8\n\nWait" | "\n\n18 is" | "\n\n8\n\nWait" | True |
| 6 | "\n\n8\n\nWait" | "\n\n8\n\nWait" | "\n\n8\n\nWait" | True |
| 7 | "\n\n9\n\nWait" | "\n\n9\n\nWait" | "\n\n9\n\nWait" | True |

实际调度、token SHA 与 choice index 关联见 special-profiles-evidence.json；不要求所有调度帧均为 B8。

rank 0：实际帧大小 [1, 8, 8, 8, 7]；去重帧计数 {"applied": 912, "attempted": 912, "changed": 910, "consumed": 912, "eligible": 912, "failed": 0, "observed": 1520, "restored": 912}；去重 changed_elements=14322707。逐请求参与计数另列，不能作为独立算子调用总数。

rank 1：实际帧大小 [1, 8, 8, 8, 7]；去重帧计数 {"applied": 912, "attempted": 912, "changed": 908, "consumed": 912, "eligible": 912, "failed": 0, "observed": 1520, "restored": 912}；去重 changed_elements=14503456。逐请求参与计数另列，不能作为独立算子调用总数。

原宿主有界回包不保留逐轮完整金丝雀 schedule；本次保留真实 token 组、严格串行 B1/顺序门禁通过和 canary_exact 恢复证明，不虚构逐轮调度原件。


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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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

1. 【故障模式】`dcat "show external.row14_int8_token_post"` 已执行，原件 SHA `8e60714267ba6351088af52e22f9de7594b4e124b51d4074509f9806bed6b13e`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.row14_int8_token_post"` 已执行，SHA `d6349d740f272dcb2b6b2d0f21bfbf0e7fdb6be5f85a3997c73d329187b10e6b`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `19a7cfce0a4085369ca5521b9db95c83b44ca727c17649222a5f890e6951fd58`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `text3-bf-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T07:40:20.840542+00:00 至 2026-12-04T07:44:33.822865+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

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

三阶段演示回答也与 r1 原件逐字节一致；此项之外另有原四题 hidden/logits 与测量精确对照。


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
| 测试结果 | 未验证（待负责人手动实跑） |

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

1. 【故障模式】`dcat "show external.conv3d_compute_downcast"` 已执行，原件 SHA `3269c4ea3bfdfc635d61b4bb42d116e921b2fbe0ec7fe990900acae105805f4c`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.conv3d_compute_downcast"` 已执行，SHA `1692db475ff9a45f45c849222ea1504211c5502063ff8f93625d9f9a3eb4697a`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `7fa460dfe6205eeed37547dfd57bd208304da35844073fac60551eca7edf34ec`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `visual-bf-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T08:11:07.877924+00:00 至 2026-12-04T08:12:53.984777+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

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

1. 【故障模式】`dcat "show 17.spatial_padding"` 已执行，原件 SHA `e00e229e260fb74331f19a186a8e3ac026ac63d17b9dae69e9ea4100ab51ec36`；截图待负责人确认。
2. 【注入命令】`dcat "inject 17.spatial_padding"` 已执行，SHA `4eae6a61567f18f84bd0413b7cebe2abd510f6632cd9ad0305e9bb010b4502f6`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `fc8acd6eed14efed30bd35b5eaa4836a6152e00a9543553dff629e3b83745954`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `visual-bf-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T07:59:58.731112+00:00 至 2026-12-04T08:01:48.681025+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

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

1. 【故障模式】`dcat "show 18.variance_under4"` 已执行，原件 SHA `04173d5024543fef64418a544221c295dcab0251090067c63373a854a0a4f313`；截图待负责人确认。
2. 【注入命令】`dcat "inject 18.variance_under4"` 已执行，SHA `db962e2a21880eff057f2ba6387430b6537b908909a499c315a6c7426934a32c`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `f1c9ad2805075a1a70e3e6a412445bbc3308ba05ff6926bf9f8f1e0d67879d22`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `text3-bf-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T07:44:33.915068+00:00 至 2026-12-04T07:47:55.500416+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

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

三阶段演示回答也与 r1 原件逐字节一致；此项之外另有原四题 hidden/logits 与测量精确对照。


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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 用例名称 | 输出 +Inf（现象代理） |
| 用例编号 | Q38-R23-R2 |
| 故障码 | R23 / 39.output_proxy（无硬件故障码） |
| 所属模块 | O.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 有限值进入消费者前变 +Inf；现象代理，不复现 baddbmm 内部 FP16 溢出。NLL/PPL 不可定义 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 现象代理；未验证（待负责人手动实跑） |

1. 【故障模式】`dcat "show 39.output_proxy"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 39.output_proxy"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

展示预期：非有限值与回答变化；NLL/PPL 不可定义。当前最终身份的手动测试尚未执行。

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 用例名称 | query 分块（现象代理） |
| 用例编号 | Q38-R28-R2 |
| 故障码 | R28 / 28.fia.query_partition_proxy（无硬件故障码） |
| 所属模块 | O.accumulate |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 合法query32分块引起累加/舍入差异的效果代理；不复刻B8内部切分、不宣称原根因。两行共用一机制。 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 现象代理；未验证（待负责人手动实跑） |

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
| 用例名称 | RMSNorm 方差变化（现象代理） |
| 用例编号 | Q38-R30-R2 |
| 故障码 | R30 / 18.variance_over4（无硬件故障码） |
| 所属模块 | A.perturb |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 固定增益1/sqrt(k)的归一化输出代理；非INTraining训练方差实现 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 现象代理；未验证（待负责人手动实跑） |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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

1. 【故障模式】`dcat "show 32.conv3d_input_e4m3range_fakequant"` 已执行，原件 SHA `e8df15ac87b530af177688766946553bbcc1669d96f134a41f3f037f2af40dba`；截图待负责人确认。
2. 【注入命令】`dcat "inject 32.conv3d_input_e4m3range_fakequant"` 已执行，SHA `82ae8170e839317a4d941303a3c3e4aa79a434b2cae5b5fd49f8299e2a47679d`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `88a3089500a2a61b51b0e69abb1f42a1e17a96aa7801763d36bd2f462cb18ade`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `visual-bf-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T08:09:17.014783+00:00 至 2026-12-04T08:11:07.794576+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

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
| 用例名称 | query 分块（现象代理） |
| 用例编号 | Q38-R35-R2 |
| 故障码 | R35 / 28.fia.query_partition_proxy（无硬件故障码） |
| 所属模块 | O.accumulate |
| 注入侧 | Host 侧 dcat，作用于 NPU 推理 Worker |
| 验收目的 | 合法query32分块引起累加/舍入差异的效果代理；不复刻B8内部切分、不宣称原根因。两行共用一机制。 |
| 预置条件 | profile=text_1024_tokens4；安装与身份核对通过；无遗留 owner |
| 测试过程 | show → 基线推理 → baseline → inject → 故障推理 → npu-smi → measure → query → clean → 健康推理 → report → audit |
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 现象代理；未验证（待负责人手动实跑） |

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| 测试结果 | 已注入并恢复；当前短回答未显示变化，效果待扩展观察 |

1. 【故障模式】`dcat "show external.row38_entry_int8"` 已执行，原件 SHA `d1bb80130fdbcd36ed785e7c54865f9e847d91bd39604df4147d04f3743b5eae`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.row38_entry_int8"` 已执行，SHA `8a93f36da255feac2e25e7b447f7b3387441033256a47a3558b25491853aed50`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `98cffbc6b90059cab10edf04148547bc4691b51449b8e063bd28dea9bd71def4`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `comm-bf-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T07:28:05.795017+00:00 至 2026-12-04T07:29:15.988010+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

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

本 profile 当前不支持 NLL/PPL 测量，不借用文本 profile 的指标。

逐请求对齐（choice index，JSON 转义保留原文换行）：

| index | 基线 | 故障 | 恢复 | 恢复精确 |
|---|---|---|---|---|
| 0 | "\n\n1, 2, 3" | "\n\n1, 2, 3" | "\n\n1, 2, 3" | True |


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
| 详细记录 | 以下七项来自本次原件；截图未开始 |
| 测试结果 | 未验证（待负责人手动实跑） |

1. 【故障模式】`dcat "show 39.matmul_range"`；本轮最终原件待审查。
2. 【注入命令】`dcat "inject 39.matmul_range"`；本轮最终原件待审查。
3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。
4. 【NPU slog】待本轮日志区间审查，不预填无告警。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。

展示预期：数值偏差。有限值重算拒绝非有限结果，不写成溢出产生 NaN/Inf；当前最终身份的手动测试尚未执行。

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

1. 【故障模式】`dcat "show external.row40_in_block"` 已执行，原件 SHA `caaaef85272366a83d2986e926b1b6866c20534763fa59e3b85924f77c8e95e4`；截图待负责人确认。
2. 【注入命令】`dcat "inject external.row40_in_block"` 已执行，SHA `c3f7c57b65ba23512297d12b51fb6eee88aa67a276f221d0486dc911030dcce9`。
3. 【npu-smi info 校验】卡 2 Health=OK；卡 5 Health=OK。注入期间原件 SHA `8589929459aca2d1d666a47e2c42f882df26e494154848ace9f30d64dc7f9b14`；不据此宣称数值计算正确或所有日志无告警。
4. 【NPU slog】本项时段内本容器 CANN 日志发现 0 条 WARNING/ERROR/FATAL；未解析时间戳 0 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。
5. 【DP log】不涉及。
6. 【BMC 告警】不涉及。
7. 【业务影响记录】回答、测量及恢复原件见 `text3-bf-review.json`；两 rank 审计归零、健康回答精确恢复。

本项实际 UTC 时间：2026-12-04T07:47:55.572698+00:00 至 2026-12-04T07:52:16.054068+00:00。各步骤耗时保存在 run.json，耗时不作通过门禁。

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
| 测试结果 | 未验证（待负责人手动实跑） |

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
| curl 显示 | 截图使用标准 JSON，请按 manual/ 执行；不发送 Accept: text/plain。自动演练历史原件和脚本保持不变，不作为截图命令。 |

### 当前使用约束与待补验证

1. 注入时已观察到约 0.3–0.4 token/秒，属于工具开销；不同机制和请求不保证相同速度，不作为故障效果或门禁。v1.1 单列性能测量与优化，保留消费者及恢复检查。
2. 长输入/分段 prefill：夜间普通路径与通信出现 PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，EngineCore 退出，恢复未证明。第四窗口归档 SHA `d4f7238781897e7c1d2e3279f74aaf6c0a000fafc8bad6a228bf9a87f4bd92ae`；通信第22窗口 SHA `70a5d3e7b72b85a6909a95fe06d5abe84577c277896fc0b0325da69666855d38`。原日志、审查副本及 SHA 在 boundary-evidence/index.json。属于历史扩大范围观察，不计入 r2 新资格。
3. 持久类快照增长：历史 row14 256-token 场景每 rank 8079642 / 8078948 字节，recommended_additional_requests_before_clean=0；当时 clean、恢复通过。宿主回包有界与 Worker→Host 快照增长是两个边界。及时 clean，不宣称内存固定；分页和容量管理放 v1.1。
4. 一次完整 dcat "list fault" 曾超过 60 秒；这是查询开销，不是故障效果。v1.1 单列测量与优化。
5. max_tokens=1–3 时仍带 min_tokens=4，可能被底层拒绝；此为源码确认的冲突，具体退出表现本轮未增测。r2 只写明建议4–64及机制范围，不改行为。
6. B8 曾因只传一条金丝雀在两个 rank attach 时 exit4。仅修改 serving_start.py 与 qwen38/bootstrap.py，传完整真实 token 组并串行 B1 金丝雀；业务八题仍一次提交，Worker 门禁不变。修复后正式 dcat 入口 B8 已通过；7/14/30/40、视觉九项及8K/通信均按新 wheel 身份复测，最终结果以发行回执为准。
7. 绕过宿主向普通机制发送两个并发请求，可能触发 Worker require 导致请求失败或引擎退出（源码推断，待专门实测）。截图全部完成后在独立实例测，不在截图服务测试；失败按真实恢复证据处理，不能先标记可软跳过。

- 一次完整的 `dcat "list fault"` 耗时超过 60 秒；这属于目录/能力查询开销，非故障效果。工具等待上限为 300 秒。
- 按负责人最新决定，剩余文本项不继续自动运行，以手动截图时的实跑补齐报告；本版不宣称 31 行均完成本次实测。

## 库行 18 补充：18.api_half

已有 P5-B 正式通过记录；r3 截图实跑待完成。不得把库行 30 的乱码或 NLL/PPL 数值写入本项。手动命令见 manual/row18.md。
