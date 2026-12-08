> 2026-12-08：.86 准备方案已撤回待审，先做 0.30 无设备守卫与驱动检查；未发黄区。ca63 同环境回归 33/61，视觉窗口在跑。详见 decision-030-preflight-20261208.md。

# ca63 单一候选回归：29/61

阶段2完成：R1 21/21、R2 8/8独立复核通过，分别3742.55秒和1641.01秒，同一ca63源码清单5cd5c745…；R1/R2均已关闭，剩余32名正在按新窗口回归，实时部署状态见执行状态。历史各候选累计61/65。黄区审批材料已准备完成；不打标签、不改LATEST、不授予L3。

[R1结果](ca63-regression-r1-result.md) · [R2结果](ca63-regression-r2-result.md) · [执行状态](implementation-state.json) · [逐项台账](a2-65-progress.json) · [执行计划](ca63-single-regression-plan.md)。[黄区方案](yellow86-live-binding-plan.md) · [执行任务书](yellow86-ca63-execution-taskbook.md) · [准备检查](ca63-yellow86-preparation-checks.json)。准备包SHA：cd09420e9329922f6d4a8a492db5dd096e8bd4b98664ba546b3ea76c9024bf22；等待负责人批准，未发送黄区。下面为新计划开始前的历史汇总。

# 最新状态：61/65，当前验证窗口已全部关闭

详见[一页结果](a2-contracts-current-summary.md)、[65名台账](a2-65-progress.json)、[固定层缺口表](fixed-layer-gap-report.md)。剩余3名本轮阻塞、第39行按要求不改；黄区双窗口方案待批准。当前可开启0/65。以下保留历史节点。

## 历史状态：60/65

第26与20行独立复核通过，见[26结果](ca57-native-row26-result.md)、[20结果](ca61-native-input-result.md)。第41行ca63最后一次观测修复上卡中；实时阶段以[执行状态](implementation-state.json)为准。以下为历史节点。

## 历史状态：58/65

C25 Native HCCL 独立复核通过；窗口已关闭。见 [结果](ca55-native-hccl-result.md)。下一项为 Native 第 26 行观测准备。以下保留历史节点。

## 历史进度：57/65 独立通过，ca55 Native HCCL 运行中

C15四项独立复核通过；当前 ca55 启动中、尚无可开启项。详见 ca54-pre-rope-result.md 与 ca55-native-hccl-execution-plan.md。以下为历史记录。

当前：A2 故障与恢复累计 **53/65**。C21同块错槽在真实写后字节证明处拒绝，两轮修复后本轮阻塞；跨块共用该证据路径暂不运行。标准clean和双rank审计零已复核。ca54 C15四项无设备618/618通过，已启动独立窗口，绑定前当前可开启0/65；C11仍单项阻塞。

# 共享契约 A/B 批检查点

历史检查点：A2实际故障和恢复42/65，通信ca37独立通过；C20实际释放顺序独立通过但不计新增故障名。ca38正在进行只读attention观测。详见[状态文件](implementation-state.json)、[通信复核](ca37-collective-independent-review.json)与[固定层缺口表](fixed-layer-gap-report.md)。

历史检查点：C01/C02 在 ca18 完成13/13实际故障和精确恢复，独立复审通过。该窗口共绑定6/38、可开启13/65（13未验证可用、52未知），窗口已关闭，新进程重新绑定。ca19量化组8/8实际故障与恢复已独立复核通过，累计9/38、21/65。ca21权重组正在A2启动。

- [B 批逐组状态](b-execution-plan.md)、[C01/C02 原件独立复审](ca18-module-independent-review.json)、[当前执行状态](implementation-state.json)。
- [kit-a5 取件、离线评估和待件说明](offline-observation-review.md)、[ca05只读自测](ca05-offline-observation-selftest.json)、[无设备导入检查](kit-a5-no-device-review.json)。
- [黄区 .86 现场绑定方案（待负责人审阅）](yellow86-live-binding-plan.md)。

蓝区A2 TP2的C23/C36/C37/C38已在ca14完成绑定并独立复核；四profile标准空clean前后完整logits一致，双rank审计归零，窗口关闭。本地CPU395项通过、3项转镜像验证；无设备398/398通过，完整绑定4/38。B/C数值与存储契约仍未完成，不把底座绑定当作65名可注入或L3通过。

- [A2当前绑定样例](a2-foundation-binding-sample.json)与[实机复核](ca14-protocol-review.json)。
- [A2真实只读普查输出样例](a2-readonly-output-sample.json)：来自ca05，明确标注历史身份，不迁移为ca14资格。
- [TP1/4/8+EP逐项CPU状态](cpu-topology-65-states.json)：合成证明只用于规则测试。
- [黄区取件校验和命令](yellow87-readonly-commands.md)：kit-a4独立只读工具，.87现场尚未验证。
- [B/C的N-rank计划](bc-n-rank-plan.md)、[影响分析](a-impact-review.md)、[实现边界](foundation-binding-implementation.md)、[字节比较](ca14-byte-comparison.json)。

原SHA256SUMS和audit-verification.json保留为实施前快照；当前文档清单见implementation-SHA256SUMS。ca04部分C23曾被误计为完整绑定，已更正为0。ca09、ca13失败原件保留且不计通过。rc1、标签和LATEST不变。

- [量化组独立复核](ca19-quant-independent-review.json)、[权重组计划](parameter-binding-plan.md)、[ca21字节比较](ca21-byte-comparison.json)。

- 权重组8/8：[独立复核](ca21-parameter-independent-review.json)，A2累计故障与恢复29/65。ca22 logits窗口运行中，当前部署可开启数独立记录。
- [黄区双窗口固定候选方案](yellow86-live-binding-plan.md)：ca21，21+8项，窗口1改max-num-seqs=8，等待负责人批准。

- [固定层缺口与拦截能力表](fixed-layer-gap-report.md)：module 5/10、dispatch 3/15、native 1/7、control 4/6为ca21历史绑定；不是0.30绑定。
- eager事实/非eager未知的最小改动已通过本地454项，3项镜像待验；尚未加入运行中的ca22。
