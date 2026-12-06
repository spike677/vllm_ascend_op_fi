# v1.1 第一批执行任务表

更新时间：2026-12-06T19:31:04.096710+08:00。当前窗口：rc1-acceptance-20261206/a04。

|任务|状态|依据|
|---|---|---|
|C01 库行1 RoPE配置故障|A2_REVIEW_PASSED|configuration-review.json|
|C08 库行8 PCP/DCP配置故障|A2_REVIEW_PASSED|configuration-review.json|
|L3 rc1 65公开名 / 67内部配方登记|C22_ACCEPTANCE_SURVEY_RUNNING|rc1-registration-state.json|
|V01 StackAdapter|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V02 只读普查|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V03 Qwen角色层与65/67等价|CPU_PASSED_CURRENT_NO_DEVICE_PENDING|cpu-adapters-current.json|
|V04 V2-Lite 18/22/39|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V06_STATIC V4静态草稿|T0_T7_AND_CORRECTION_REVIEWED|v4-feature-profile-draft.md|
|V4_ONSITE 第三批V4/0.30现场注入|WAIT_EVIDENCE||
|V07_BUILD 公开A3 CANN9.2.1无设备Native构建|IMAGE_PULL_RUNNING_BUILD_CONTROLLER_WAITING|public030/registry-a3-probe.json|

配置实验①已完成。c22②作为验收路径摸底，统计见 rc1-registration-tasks.md；c23 统一重跑 65 项 L3，旧记录不迁移。v1.1 A2 等 c23 完成后开始。当前不打标签、不切 LATEST。
