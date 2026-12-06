# v1.1 第一批执行任务表

更新时间：2026-12-06T21:55:40.363269+08:00。当前窗口：rc1-acceptance-20261206/a07。

|任务|状态|依据|
|---|---|---|
|C01 库行1 RoPE配置故障|A2_REVIEW_PASSED|configuration-review.json|
|C08 库行8 PCP/DCP配置故障|A2_REVIEW_PASSED|configuration-review.json|
|L3 rc1 65公开名 / 67内部配方登记|C22_SURVEY_COMPLETE_C23_PENDING|rc1-registration-state.json|
|V01 StackAdapter|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V02 只读普查|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V03 Qwen角色层与65/67等价|CPU_PASSED_CURRENT_NO_DEVICE_PENDING|cpu-adapters-current.json|
|V04 V2-Lite 18/22/39|CPU_AND_NO_DEVICE_PASSED_A2_PENDING|cpu-v11-a03.json|
|V06_STATIC V4静态草稿|T0_T7_AND_CORRECTION_REVIEWED|v4-feature-profile-draft.md|
|V4_ONSITE 第三批V4/0.30现场注入|WAIT_EVIDENCE||
|V07_BUILD 公开A3 CANN9.2.1无设备Native构建|NO_DEVICE_BUILD_PASSED_YELLOW_A3_PENDING|native030/build.json|

配置实验①已完成。c22②作为验收路径摸底，统计见 rc1-registration-tasks.md；c23 统一重跑 65 项 L3，旧记录不迁移。v1.1 A2 等 c23 完成后开始。当前不打标签、不切 LATEST。

摸底已结束：40项原件采集通过、25项失败、0项正式登记。详见 c22-survey-summary.md。a06补采30/30项c22日常原件已结束；a07当前安装诊断候选CPU185/185、无设备安装通过。V4 post-prepare契约及下一窗口观测单已完成；NaN已用8份真实样本证明是现有where链的位模式变换；对应设备参考仍严格比字节。













a06补采30/30通过并关闭，详见c22-daily-originals-review.md。a07已启动c23诊断候选full-c23-diag2，25项固定计划；先取LM-head、KV位模式与通信失败输入。未发布、未登记、未切LATEST。

2026-12-06T21:55:40.363269+08:00：a07第26行和int4 token_post诊断通过，其他项继续。12份真实输入校准通过，LM-head使用FP32累加误差界和逐位加法/截尾语义；CPU189项通过。最终c23尚未冻结，登记0。
