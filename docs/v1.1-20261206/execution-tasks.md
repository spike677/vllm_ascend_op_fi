# v1.1 第一批执行任务表

更新时间：2026-12-06T21:18:56.022451+08:00。当前窗口：rc1-acceptance-20261206/a06。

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

摸底已结束：40项原件采集通过、25项失败、0项正式登记。详见 c22-survey-summary.md。当前a06补采30项c22日常原件；c23诊断候选CPU185/185、无设备安装通过。V4 post-prepare契约及下一窗口观测单已完成；NaN归因等待c23原始位模式。











<!-- a06-progress -->
a06 c22日常补采：25/30，通过项 quant.activation_requant, lm_head.accumulation_precision, weight.scale_corruption, quant.requant_path, quant.rounding_bias, kv.misdirect.in_block, kv.misdirect.cross_block, weight.precision, activation.precision, kv.bitflip_sign, kv.bitflip_exponent, kv.zero, kv.nan, kv.random, kv.precision, vision.operand_quant, vision.input_quant, quant.batch_scale_crowding, kv.key_quant.int4.head_post, kv.key_quant.fp8_coarse.token_post, kv.key_quant.fp8_coarse.head_post, kv.key_quant.int4.token_pre, kv.key_quant.int4.head_pre, kv.key_quant.fp8_coarse.token_pre, kv.key_quant.fp8_coarse.head_pre；当前 attention.destination_misdirect / 0-4。失败 0。c23 a07 已准备，候选 full-c23-diag2 (0800f6c0)，不占卡。
<!-- /a06-progress -->
