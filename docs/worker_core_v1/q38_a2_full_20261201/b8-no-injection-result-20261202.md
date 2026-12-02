# B8：无注入对照与旧证据定性

组合：A2 / Qwen3.8 W8A8 / 0.26 / CANN 9.1 / TP2，卡 2/5。结论只适用于本次观测，不授予最终资格。

## 无注入对照

窗口 `p1-1796196178411752681`，源码清单 `9222a23937224c5176fe0e169455a1df930f0dc0934c7f471c6b181088d8166e`。开始和结束审计都证明未创建故障 Runtime、binding 为 0、观测器已清理。完整原件 SHA `5029f39539047bcaa8aea65afef33a8c88a84f1817202f40edb531f4afd2052f`，48,238,066 字节；本地索引 `experiments/q38_a2_full_20261201/evidence/b8-noinjection-9222/sources.json`。

独立审查 `b8-noinjection-9222-review.json`：`NO_INJECTION_EXACT_ACROSS_OBSERVED_PARTITIONS`。每 rank 都覆盖 8 个真实请求 × 4 个生成位置，完整 hidden/logits 逐位一致；所有观测 decoder 层输入/输出也一致，首个差异层为 null。

各阶段每 rank 的前向请求数都为 `[1,8,8,8,7]`，但 reverse1/reverse2 的首个请求不同，实际批次成员及生成位置不同，各有 8 个 rank×请求位置处在不同大小的批次中。不能只凭请求数列表判定划分相同。审查原件保存了每次调用的完整成员列表。repeat 与 baseline 的划分相同，另外两组对照满足不同划分要求。

因此这次没有发现部署在不同划分下自行产生数值漂移。按负责人分支 3，继续检查 a7e2 的证据路径；没有改变恢复容差。

抢占与隔离：UTC 07:22:58.814522 开始，07:28:37.487682 结束（北京时间 15:22:58–15:28:37）。仅停止卡 5 上 `/ptq_112f5b7663f7759c_op14-op6-s02_dev5_slot0_f9acf537`，镜像 `cann:9.3.0-910b-ttk-atk26.7.8-campaign`。采用有界 stop 监控，未改派发器配置，结束撤销监控，容器保留；控制器确认 isolation_removed=true。诊断请求阶段 93.080 秒，不用于最终 49 项耗时估算。

## a7e2 的两个问题

1. 恢复审查按完整批次的 hidden 指纹比较，未按真实请求区间分解。例：cycle0 baseline 首次 hidden 为 `[14,5120]`，repeat1 为 `[13,5120]`，首个逻辑请求也不同，无法直接比较这两个整批张量。原件没有逐请求 hidden 切片，不能反推并追认通过。
2. 三循环 fault 也使用线程并发提交，实际 shared-scale 的参与请求及位置不同。cycle0/2 每 rank 32 个位置中有 24 个 fault logits 指纹不同、4 个 prefix 不同。这是故障刺激不同的混杂因素，不能归因成 kernel 缺陷，也不能删掉这些差异来放行。

可重现的原件分析为 `diagnose_batch_originals.py`，结果 `batch-a7e2-diagnosis.json`。旧状态继续保持 NOT_PASSED。

## 修复与复测

EFFECT-RAW 新增逐请求完整 hidden 区间指纹，仍保留原整批指纹。审查器要求每个区间连续、无重叠、覆盖全部原张量，核对形状、dtype、非有限计数及 SHA；缺失或不一致拒绝，数值容差仍为零。历史原件仍走原严格规则。

B8 固定题集改为一次 HTTP prompt-list 提交，由 vLLM 创建八个真实请求并自然调度；不预登记请求、不改调度器、不强制 batch。该验证明确登记为此提交方式，不声称证明任意独立客户端到达时序下故障结果相同。故障阶段实际命中和三循环完整数值指纹仍严格比较。

修复相关 CPU 56 项通过；运行快照 `481d9293e59729e4027b196407c8b6b3e9b5468fb63f155ea80fe46535add75a` 与这次 CPU 的 688 个共有源文件相同。窗口 `p1-1796196829945275179` 已完成，935.526 秒，exit 0；独立总审 `batch-481d-strict-review.json` 为 PASSED，issues=[]。

同 Worker 的 A/B/B 三循环，各有 1824 条双 rank 实际命中；完整 hidden、logits 和命中指纹三循环相同。每 rank 的 repeat1/repeat2/OFF/health 各 32 个完整位置逐位恢复，真实 QMM 消费、区域恢复与资源清零通过。三循环 logits SHA 为 `6f5b0e575a6900ba2a397c832dedf31e6ce80365aedecdeff5d28c58203d61a9`，hidden SHA 为 `190af573a7208c9c6948665da18366323311c143329bc6ab131a2f36c3753f8d`，命中 SHA 为 `262013f4f1b248cfa4652a0569c43966b9217d74ad2de4247d4d834a92d0228c`。

抢占隔离从北京时间 15:33:50 开始，15:49:38 已结束。仅停止卡 2/5 上占用任务及其重派实例，逐容器名称、镜像与时间保留在本窗口 isolation.jsonl 原件；监控已撤销，派发器配置未改动。此结果仍是冻结前开发门禁，不替代新压缩协议及最终身份回归。

后续压缩接线的完整 CPU：538 项，536 通过，2 个既定理由跳过（`cpu-1796196960695160200.json`）。它包含 B8/8K 的最终 profile 接线；正在运行的开发窗口使用自己的不可变快照，不借用后续代码的检查结果。
