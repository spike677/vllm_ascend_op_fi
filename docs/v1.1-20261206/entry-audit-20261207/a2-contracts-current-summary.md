# A2 共享契约实施结果

累计 **61/65** 个公开名完成实际故障、真实消费、标准clean、双rank审计归零，并经独立复核确认16组基线/故障/恢复完整回答和logits与c22原件逐位一致。这是各候选窗口累计数，不能当作新进程的可开启数。当前验证服务均已关闭、卡2/5已释放，当前可开启 **0/65**；最后ca63窗口为10/38契约、1/65可开启。

|组|通过公开名|独立复核候选|
|---|---:|---|
|模块|13|ca18|
|量化|8|ca19|
|权重|8|ca21|
|LM-head/logits|4|ca23|
|视觉|5|ca25|
|RoPE|2|ca28|
|采样|1|ca31|
|通信入口|1|ca37|
|attention denominator|1|ca39|
|post/generic KV|10|ca50|
|pre-RoPE KV|4|ca54|
|Native HCCL|1|ca55|
|Native 第26/20/41行|3|ca57/ca61/ca63|

剩余4名：
- `attention.alias_write_loss`：故障结果仅6/16与c22一致；恢复16/16、审计零。两次修复后本轮阻塞，原因尚未证明。
- `kv.misdirect.in_block`：实际写后字节证明拒绝；标准clean、审计零。两次修复后本轮阻塞。`kv.misdirect.cross_block`依赖同一未证明路径，未继续运行。
- `matmul.accumulation_range`（第39行）：按负责人要求保持不变，不记作通过。

最新Native窗口：[26行](ca57-native-row26-result.md) 690.45秒；[20行](ca61-native-input-result.md) 803.85秒；[41行](ca63-native-tail-result.md) 588.42秒。第41行最后一次修复只涉及观测器、关联审查及测试，无设备658/658；原故障数学、Native库未变。

[65名逐项台账](a2-65-progress.json) · [fixed_layer缺口/拦截表](fixed-layer-gap-report.md) · [执行状态](implementation-state.json)。eager仅记录事实；非eager保持unknown，原因“需要 eager”。TP4/8仅CPU，不声明NPU实测。

[黄区.86方案](yellow86-live-binding-plan.md)已按固定ca21拆为两个窗口：21名模块/量化、8名权重；窗口1max-num-seqs由1改8，窗口2重点核验CANN9.2.1的ACL恢复。共享恢复异常则不进入下一窗口；分别记录契约复用/修改/不可用和人工耗时。方案待负责人批准，尚未向黄区发起安装或注入。

分支 `codex/blue-v11-contracts-20261207`。本轮不冻结、不授予L3、不改rc1或LATEST。完整原件保留在124项目目录及本地 `.codex-tmp/contracts-evidence/`，各组报告列出SHA。
