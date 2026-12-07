# v1.1 第一批执行任务表

更新时间：2026-12-07T18:41:44.219252+08:00。A批蓝区闭环：ca14在A2 TP2完成C23/C36/C37/C38四项底座绑定，四profile空clean前后完整logits逐位一致，双rank审计归零，窗口关闭。本地CPU395项通过、3项转镜像验证；无设备398/398通过。38项完整绑定4项；其余B/C依赖仍待实现，不授65名注入资格。C20仅17个KV依赖，TP1/4/8+EP状态矩阵及B/C N-rank计划已交付。.87只读工具kit-a4待现场执行。rc1、标签和LATEST不变。

历史M06、V01–V04结果保留在下表；不能代替当前共享契约新身份的验证。实际窗口和下一步见[状态文件](entry-audit-20261207/implementation-state.json)。

|任务|状态|依据|
|---|---|---|
|C01 库行1 RoPE配置故障|A2_REVIEW_PASSED|configuration-review.json|
|C08 库行8 PCP/DCP配置故障|A2_REVIEW_PASSED|configuration-review.json|
|历史 c23 L3摸底（rc1.1已取消）|原件保留；登记0；不发布rc1.1|c23-r2-close-summary.json|
|V01 StackAdapter|QWEN_A2_REVIEWED_64_PASSED_1_PREEXISTING_BLOCKER|v11-q04-closed.json|
|V01 逐入口依赖与泛用化设计|DESIGN_V2_APPROVED_A_IMPLEMENTING|[设计v2](entry-audit-20261207/deployment-binding-design.md)、[A/B/C清单](entry-audit-20261207/first-batch-approval.md)|
|V02 只读普查|QWEN_A2_REVIEWED_64_PASSED_1_PREEXISTING_BLOCKER|v11-q04-closed.json|
|V03 Qwen角色层与65/67等价|QWEN_A2_REVIEWED_64_PASSED_1_PREEXISTING_BLOCKER|v11-q04-closed.json|
|V04 V2-Lite 18/22/39|POSTPONED_BY_OWNER_M_BATCH_FIRST|no-device-v11-a04.json|
|V06_STATIC V4静态草稿|T0_T7_AND_CORRECTION_REVIEWED|v4-feature-profile-draft.md|
|V4_ONSITE 第三批V4/0.30现场注入|WAIT_EVIDENCE||
|V07_BUILD 公开A3 CANN9.2.1无设备Native构建|NO_DEVICE_BUILD_PASSED_YELLOW_A3_PENDING|native030/build.json|
|M1 逐能力四态准入|A2通过；第二环境待现场证据|m06-result-20261207.md|
|M2 inject命中与消费门槛|8正例＋1负例通过|m05-independent-review.json|
|M3 list/show环境状态|A2_ALL_65_NAMES_67_RECIPES_DISPLAY_PASSED|m-implementation-state.json|
|M4 0.30实际入口适配|CPU/安装/A2回归通过，黄区0.30待测|m4-yellow-030-observation-and-acceptance.md|
|M5 Native环境组合包|NO_DEVICE_BUNDLE_VERIFIED_YELLOW_NPU_PENDING|m-implementation-state.json|
|M6 环境预检与说明|无设备预检及A2命令复核通过|m05-result-20261207.md|
|M7 export-cfe正式ELF模板|PENDING_YELLOW_Y1_RULES|m-implementation-state.json|
|M8 dcat_compat正式ELF规则|PENDING_YELLOW_Y1_RULES|m-implementation-state.json|

当前有效顺序（2026-12-07附件e111a041）：q02→q03→q04完成并封存；M1–M6计划已获负责人“按计划实施”确认，独立开发分支推进；s02、v01、V04实机与V05以后暂缓。第39行视觉QMM修复待负责人决定。详见 multi-image-plan-20261207.md、multi-image-priority-state.json。无标签、无LATEST切换、正式登记0。以下为历史记录，不覆盖此安排。

c22 验收路径摸底已结束：40 项采集及独立审查通过、25 项失败、正式登记 0。c22 日常对照原件 30/30 项已完成并封存（a06）。

a07 只用于修复诊断，4 项完整采集通过、5 项失败、16 项未运行；实际输入和 12 份校准已齐，故在完整单项和标准 clean 边界关闭，双 rank 审计归零，隔离已撤销。其结果不计入正式资格。

修复候选 full-c23-r1（源码提交 34f482ba，源码清单 dac257d654ad44edadddf39ec6bbc54940be4ee64676b429f3bb20d634ec2a78）已完成 CPU 189/189 和无设备检查。a08 与 a06 保持相同 30 项、8 题及 4/8 token、顺序、图片和部署，比较故障与恢复完整 logits；通过后同一身份重跑全部 65 公开名 / 67 内部配方 L3。c22 和旧诊断结果均不迁移。

V4 三路径 post-prepare 契约和黄区下一窗口观测单已完成（v4-post-prepare-contract.md、v4-next-window-observation.md）。NaN 归因已用真实位模式复放完成；实际写入及恢复继续严格比字节。配置第 1、8 行实测已完成，V01–V04 A2 排在 c23 L3 之后。当前不打标签、不切 LATEST。

2026-12-06T22:09:51.278094+08:00：V01–V04 当前 a04 候选本地 CPU 与无设备独立安装均 235/235 通过，安装路径全部来自 wheel。源码清单 28300c007d4e39fbae5dea76f8e2c4335b2ba60695f9fff1baca37d94152f3b4。该候选尚未 A2、不授予资格，不进入 c23 发行。

日常对照正式复审：30/30 全部逐位一致；a08 已关闭、审计归零、隔离撤销。a09 已启动同一 c23 身份的首组 12 项 L3，正式登记仍为 0。

c23 L3 进度：r2 的65项均已有结果，独立审查64完整通过、1项首循环失败，正式登记0；窗口已关闭。视觉QMM关联修复需超出原“仅验收路径”范围的明确批准。

2026-12-06T23:24:26.782305+08:00：V01–V04 的 Qwen / V2-Lite 只读普查窗口 s01/s02 已准备、无设备启动预检通过（每个 5 项工具测试）。尚未启动、未占卡；源码仍为 a04 / 28300c007d4e39fbae5dea76f8e2c4335b2ba60695f9fff1baca37d94152f3b4。先完成 c23 L3 与 rc1.1；V2 实机排在 Qwen 之后。

2026-12-06T23:38:38.338951+08:00：V01–V04 的 Qwen / V2-Lite 只读普查窗口 s01/s02 已准备、无设备启动预检通过（每个 5 项工具测试）。尚未启动、未占卡；源码仍为 a04 / 28300c007d4e39fbae5dea76f8e2c4335b2ba60695f9fff1baca37d94152f3b4。先完成 c23 L3 与 rc1.1；V2 实机排在 Qwen 之后。
普查模板勘误：readonly_hccl 要求原库已预加载，因此沿用原 Native 库及 SHA 的未启用预加载；C++ state 初始为 0，只有 arm 才会改写。专用普查入口不提供注入 API，不调用 arm；只检查原有初始化条件，没有放宽 Native 门禁。

历史 r1 L3：45 项独立复核通过、3 项失败、17 项未运行；新 r2 身份尚未登记，全部重新执行。a11 收尾复审见 c23-r1-a11-historical-review.json。

V01–V04 后续窗口已预检：q01–q04 覆盖 Qwen 全65项日常单循环，v01 为 V2-Lite 18/22/39 的验收取证（8个owner），每个窗口11项无设备工具检查通过。均未启动；先完成 c23 L3，再依次 s01 → q01–q04 → s02 → v01。候选仍为 a04，工具有独立 manifest。V2 请求采用模型实存 chat_template，tokenizer_config SHA 为 31181eaf79394ea26728d95ecb54fe7c8413e6f56085dbabc8b0818134380ec8。

两项工具补采：a11 的 matmul.accumulation_range / kv.misdirect.cross_block 未登记；a13 已预检，分别用视觉输入和真实长输入证明完整重采。原 a12/a13 计划已被 r2 的 a14→a15–a18 替代，见 c23-r2-execution-plan.md；失败原件仍保留。

最终候选修订：full-c23-r2（4911067b），CPU/无设备 191/191，a11 在旧身份继续路径摸底；r2 的 30 项日常对照和全 65 项 L3 已准备，全部重跑，不迁移 r1 资格。

r2 L3 独立复核：64/65；正式登记0；日常逐位对照30/30；不发布、不切LATEST。

当前冻结阻塞：a18 的视觉 matmul.accumulation_range 被共用日常/验收 QMM 关联守卫拒绝54个目标，CPU已复现框架 squeeze(1) 形状变化。双rank审计归零，其他14项继续；最小修复提案已提交负责人确认，产品未改，不打标签、不切LATEST。原冻结时间估计撤回。见 c23-r2-a18-visual-blocker.json。

最新有效安排：见 overnight-fallback-plan-20261206.md。共享模块改动后的日常对照补足65项；a19→a20，不改产品。rc1无可跑任务时允许独立v1.1窗口，不再以rc1.1已发布作为前提；不自动发布。

2026-12-06T23:44:54.382159+00:00：a19 已关闭并封存，补采原件34项审查通过、1项视觉QMM拒绝，双rank清理归零。c23 对照尚未运行，新增通过对数为0。正式登记0，不打标签、不切LATEST。原件与本地归档逐字节核验完成。

2026-12-07T00:58:34.253413+00:00：a20 已关闭并封存，补采原件34项审查通过、1项视觉QMM拒绝，双rank清理归零。新增34项跨候选逐位对照通过，功能通过合计64/65；第39行的原始输出也单独逐位对照一致，故完整输出对照覆盖65项，但其功能检查仍失败、需负责人决定。正式登记0，不打标签、不切LATEST。原件与本地归档逐字节核验完成。

2026-12-07T01:05:17.736733+00:00：v1.1 s01 已关闭并完成独立审查、原件归档和本地逐字节校验。状态 READONLY_SEALED_REVIEW_PASSED；失败项 无；开发证据，不登记资格。

2026-12-07T01:33:38.455803+00:00：v1.1 q01 已关闭并完成独立审查、原件归档和本地逐字节校验。状态 V11_DEVELOPMENT_WINDOW_REVIEW_PASSED；失败项 无；开发证据，不登记资格。

2026-12-07T02:16:04.121299+00:00：v1.1 q02 已关闭并完成独立审查、原件归档和本地逐字节校验。状态 V11_DEVELOPMENT_WINDOW_REVIEW_PASSED；失败项 无；开发证据，不登记资格。

2026-12-07T02:57:58.718655+00:00：M批次独立分支实现中；rc1冻结、取消rc1.1。M7/M8等待Y1字符规则、$x$/#x#取值与缺值行为、退出码原文，预期转换不作为已验证事实。rc1既有证据保留，不再按旧计划发布rc1.1；当前q03/q04继续。

2026-12-07T03:00:32.850939+00:00：v1.1 q03 已关闭并完成独立审查、原件归档和本地逐字节校验。状态 V11_DEVELOPMENT_PARTIAL_REVIEW_FAILED_ITEM_PRESERVED；失败项 matmul.accumulation_range；开发证据，不登记资格。

2026-12-07T03:36:38.713828+00:00：v1.1 q04 已关闭并完成独立审查、原件归档和本地逐字节校验。状态 V11_DEVELOPMENT_WINDOW_REVIEW_PASSED；失败项 无；开发证据，不登记资格。

2026-12-07：q01–q04均已封存。a04功能64通过、1项既有第39行失败；64个功能通过项中63项与c23完整输出逐位一致，alias一项故障输出不同（基线和恢复一致）；第39行只单列输出对照一致，不计功能通过。m03已启动A2代表项窗口。正式登记0，rc1.1取消，不打标签、不切LATEST。
