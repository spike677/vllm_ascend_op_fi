# v1 效果取证与元数据准备

依据：effect-raw-decisions-20261202.txt。当前为开发状态，不是冻结交付。

## 已完成的开发核验

- 39op：A2 Qwen3.8 W8A8 0.26 TP2，两 owner，逐 rank/步非有限统计、真实消费者、完整 OFF/health 和资源审计通过，452.09 秒。首次观测的模块边界不能作为 kernel 起因。
- 32.conv3d_input_e4m3range_fakequant：同组合真实视觉请求，两 owner，各 rank 一次应用/消费/恢复，3686 个输入元素变化，原权重与 bias 未动，CPU 参考和恢复通过，388.33 秒。
- 11.faulty_requant_half：同组合两 owner，各 rank 1216 次应用/变化/消费/恢复，failed=0；620.22 秒。实际消费者使用逐元素匹配的 CPU 参考结果。诊断样本证明相同 scale 下 CPU 除法为 63.4999961853、NPU 为 63.5，导致取整差一档。详见 requant11-arithmetic-diagnostics.json。仅报告观测到的数值差异，不归因为未检查的底层指令。
- 固定镜像 CompletionRequest 实例化接受 prompt_logprobs=1、return_token_ids=true；相关 protocol/serving SHA 见 prompt-logprobs-contract-audit.json。

## 采集器契约

tools/effect_raw.py 在 Worker RAM 中暂存有界完整 logits，计算全词表统计，只输出数字、token ID 和张量 SHA；close 清空暂存。所有 JSON 严格禁止 NaN/Inf 标量。非有限分支不计算 NLL/KL。

tools/effect_raw_observer.py 使用真实 model、LogitsProcessor 和 sampler 的测试钩子。以实际 prompt token、图片标识和输出位置关联请求；不能按 B8 返回顺序拼接。重复 prompt 导致不能唯一关联时拒绝。完整 hidden 以每次前向的 SHA 记录，不输出张量。

优先用 completions prompt_logprobs 计算参考续写 NLL；它额外计算 prompt 位置，不能据此声称覆盖了 decode-only 故障。保留真实 decode 批次的补充路径只在显式 teacher_forcing 阶段把 sampler 返回 token 改为 baseline 参考 token，逐步核对已消费前缀，并禁止同时请求 API sampled-token logprobs，以免这些概率对应另一 token。该控制只属于测试采集器，不改变故障机制、配置或产品生命周期。

无注入 B8 控制已在清单 e6509905d71571c87c5c8acbeae8de5c9102d1957079b6c5f65ac0f4c6a82006 上通过：两个 rank、8 个请求、每阶段 32 个 logits 位置，baseline、两次 repeat 和参考强制 decode 均逐位一致，关闭后暂存为零，302.22 秒。见 effect-raw-smoke-review.json。它没有开启故障，不能代替机制验收；后来新增 API NLL 核对和产品入口接线，需要新快照实测。

当前仍待完成：每种 harness 的 EFFECT-RAW 接线、固定短题/答案审查、参考 NLL 与自然生成分离的整份汇总、最终身份统一回归。CPU 通过不等于这些工作完成。

## E0 与 L2/L3

- E0 不允许 FORMAL_PASS，也不导出可执行 cfe；result/effect/review 不能用 PASSED 掩盖 E0。
- 默认 list 只显示当前会话部署匹配的 L3 记录，包括 E0 和不适用项。--all 是静态诊断目录，不授予资格。show 只从 L3 读取实际目标，不猜测模块路径。
- L2 增加 semantic_role、transform、角色选点规则与模型无关的 parameter_units。规范名和已有别名保持；实现源码路径移到 l2-implementation-provenance.json，实际模块路径归 L3。
- 正式 L3 必须附 census 文件和 SHA，身份必须匹配冻结实现与部署；实际目标列表和数量必须对应。附件 SHA 纳入既有 registration_sha256，即 cfe 的 l3_record_sha256。
- 开发 census r2 保留作参考，不能当作最终身份的 census。没有完整目标证据的记录仍关闭。
- 第 3 行按负责人决定为当前组合 E0，保留配置说明。已在上述 e6509905 清单完成 386.16 秒的两个 owner 实测：每 owner/rank 256 次调用，改变元素数分别 267939/283387，全部在 FP16 normal 下界以下，正常范围变化和产生非有限值均为 0；实际 DynamicQuant Q、scale、QMM 输出、完整 hidden/logits 均不变。act3-e0-cause-review.json 判为 E0_CAUSE_PROVEN，formal_pass=false，原报告 SHA 为 15ba7346245c6c96c3b5bf8476b7f8574ebcd0722d550a3620cb0a156ae27272。

## 工具接线回归中

- 真实 dcat query 的单请求回包为 1,119,687 字节，超过旧 1 MiB 上限。CLI 工具将有界上限调整为 16 MiB，并结构化保留 transport 错误；不改变 Worker、生命周期或故障代码。CPU 包含真实 socket 大回包和超限负例，仍需 A2 三类入口验证。
- product_effect_probe 的可选 ScalarCollector 沿用原 session：baseline/repeat、enable、fault/参考强制 decode、disable、off/health、detach。任何采集失败仍走已有恢复；detach 失败也关闭只读观察钩子。当前先接文本公共入口，视觉、非有限和其它 harness 不假称已覆盖。
- 清单 437cd49efc698df785c988401960c310278a8c7c6e4cd806b991490e092ca0f8 已启动 public_core 与 effect_raw_smoke。对应 CPU 442 项、440 通过、2 项既有跳过。此处记录启动，待原件审查后补结论。
- 此快照下 18 已生成两个 owner 的 EFFECT-RAW，各 329404 字节；每 rank/阶段 16 个位置，fault/参考 decode 的 16 个位置全部有完整 logits 变化，repeat/OFF/health 逐位相同，暂存清零。22、CLI 与后续作业仍等整轮审查。
- 之后补入逐机制 baseline/fault 的实际 API prompt_logprobs 请求；与参考 decode 统计分栏，不混淆 prefill 与 decode 的执行历史。新增请求映射负例后完整 CPU 443 项，441 通过、2 项既有跳过。该后续代码必须另用新快照上机，不能沿用上段实测身份。
- 第 3 行窗口在 2026-12-02 02:17:20 UTC 解除隔离；期间只停止卡 5 上两个外部容器，名称、镜像、绝对时间保留在窗口隔离记录，未改派发配置、未删除容器或数据。

## 第 29 行后置

附件 row29-followup-20261202.txt 已原样存档；以负责人随后消息为准：先完成当前部分闭环，再实现第 29 行。当前未新增机制、未把状态写成已覆盖。后续先查真实 BN/norm 输入，不人为放大；没有原始 BNInferenceD 根因原文时保留推断标记，不声称已复现 310P 硬件。相同原因最多三次修正，之后推迟，不阻挡已完成部分。
