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

[黄区.86方案](yellow86-live-binding-plan.md)现已更新为固定ca63的两个窗口：21名模块/量化、8名权重；窗口1max-num-seqs由1改8，窗口2重点核验CANN9.2.1的ACL恢复。共享恢复异常则不进入下一窗口；分别记录契约复用/修改/不可用和人工耗时。方案待负责人批准，尚未向黄区发起安装或注入。

分支 `codex/blue-v11-contracts-20261207`。本轮不冻结、不授予L3、不改rc1或LATEST。完整原件保留在124项目目录及本地 `.codex-tmp/contracts-evidence/`，各组报告列出SHA。

## ca63 单一候选回归

负责人新计划已生效：历史61/65保持历史；本轮单一候选从 **0/61** 开始。阶段1结束时无服务运行、可开启0/65；当前窗口及实时进度以 implementation-state.json 为准。固定源码提交 `1aa0d59d`，465文件；源码清单 `5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c`；wheel `c0b9c31a5e58101360bb5f4b3689de590cb36b1de63485fadefd64132e1eb574`；源码/测试包 `56df22c2ba48213df08995e0d16a73f5f5f7d13d037e2dbe1c42131c14bdc5e7`。不再修改候选代码。

阶段1：重新无设备658/658通过，18.63秒；[回执](ca63-regression-no-device.json)。ca21→ca63新增176、修改17、同路径字节不变272；[逐文件契约影响](ca21-ca63-contract-diff.md)。接着R1模块13+量化8同一窗口，R2权重8。两窗口独立复核后更新黄区方案及任务书，提交负责人批准。剩余32名按原组窗口复测，Native三项各独立窗口。

单项失败保持首次原因，标准clean/双rank审计/恢复请求及health正常才继续；共享恢复失败停止窗口和后续队列。定位到历史差异后先报告，不直接修改。新候选须负责人批准；涉及C02/C23/C36/C37/C38全部61重跑，其他影响组+R1重跑。不打标签、不改LATEST。

### 已独立复核的 ca63 窗口

截至 2026-12-08T07:07:42.201591+00:00：历史累计 **61/65**；单一 ca63 **61/61**。下表均为新进程、新绑定、新原件；当前部署状态以 implementation-state.json 为准。

|窗口|通过名字数|失败|窗口秒数|独立复核|
|---|---:|---:|---:|---|
|R1|21|0|3742.55|[ca63-regression-r1-independent-review.json](ca63-regression-r1-independent-review.json)|
|R2|8|0|1641.01|[ca63-regression-r2-independent-review.json](ca63-regression-r2-independent-review.json)|
|logits|4|0|1124.16|[ca63-regression-logits-independent-review.json](ca63-regression-logits-independent-review.json)|
|vision|5|0|1111.41|[ca63-regression-vision-independent-review.json](ca63-regression-vision-independent-review.json)|
|rope|2|0|998.27|[ca63-regression-rope-independent-review.json](ca63-regression-rope-independent-review.json)|
|sampling|1|0|844.59|[ca63-regression-sampling-independent-review.json](ca63-regression-sampling-independent-review.json)|
|collective|1|0|1063.61|[ca63-regression-collective-independent-review.json](ca63-regression-collective-independent-review.json)|
|attention|1|0|725.41|[ca63-regression-attention-independent-review.json](ca63-regression-attention-independent-review.json)|
|kv|10|0|1685.93|[ca63-regression-kv-independent-review.json](ca63-regression-kv-independent-review.json)|
|pre_rope|4|0|1010.42|[ca63-regression-pre_rope-independent-review.json](ca63-regression-pre_rope-independent-review.json)|
|native_hccl|1|0|802.71|[ca63-regression-native_hccl-independent-review.json](ca63-regression-native_hccl-independent-review.json)|
|native26|1|0|713.14|[ca63-regression-native26-independent-review.json](ca63-regression-native26-independent-review.json)|
|native20|1|0|824.32|[ca63-regression-native20-independent-review.json](ca63-regression-native20-independent-review.json)|
|native41|1|0|588.31|[ca63-regression-native41-independent-review.json](ca63-regression-native41-independent-review.json)|
