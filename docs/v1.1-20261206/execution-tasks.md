# v1.1 第一批执行任务表

更新时间：2026-12-06T18:10:10.237596+08:00。当前窗口：c22 验收 a03；下一步：四项验收、负例、独立审查。

|任务|状态|依据/剩余|
|---|---|---|
|C01 库行1 RoPE配置故障|A2_REVIEW_PASSED|configuration-review.json|
|C08 库行8 PCP/DCP配置故障|A2_REVIEW_PASSED|configuration-review.json|
|L3 rc1 65公开名 / 67内部配方登记|A2_ACCEPTANCE_RUNNING|rc1-acceptance-20261206/a03|
|V01 StackAdapter|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V02 只读普查|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V03 Qwen角色层与65/67等价|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V04 V2-Lite 18/22/39|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V06_STATIC V4静态草稿|STATIC_DRAFT_UNVERIFIED||
|V4_ONSITE 第三批V4/0.30/Native9.2.1|WAIT_EVIDENCE||

配置实验①已完成；c22②取证完成2项，正式登记0项。第26行缺验收trace；KV int4.token_post在参考比对时失败。冻结包未修改。
a01工具传输配置错误、a02的KV失败原件均保留，双rank清理归零、隔离已撤销。v1.1 A2尚未开始。无新标签，LATEST不变。
