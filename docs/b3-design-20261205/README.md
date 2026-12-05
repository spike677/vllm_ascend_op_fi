# B.3 开发与验证入口

当前执行以[完整夜间计划](b3-plan.md)为准（2b171b8a，替代早期五项试点限制）。47项故障库配方、20项通用能力和9项框架任务正在推进；不自动冻结、不打标签、不切LATEST。分支 `codex/blue-b3-design-20261205`，B.2基线 `616cc3b1`。

- [76项任务表](b3-tasks.md)：新旧名、profile、状态、效果、开关耗时、token/s和原件。
- [当前状态](pilot-state.json)：任务表的唯一数据源，含窗口、候选身份和待决定事项。
- [任务索引核对](task-index-review.json)：逐项核对新旧名、证据路径、回执与候选源码 SHA；`verify_tasks.py` 可重新执行，不授予资格。
- [开发验证报告](b3-report.md)、[验收与新L3检查单](acceptance-checklist.md)。
- [使用说明草稿](user-guide-draft.md)：模式、命令、测量和恢复；尚未冻结交付。
- [49条历史映射/47新配方](variants.md)、[新旧名字对照](name-migration.md)、[机器可读表](variants.json)。
- [完整B.3实现](../../fault_injection/b3/)、[CPU及服务器验证工具](../../experiments/b3_full_20261205/)。
- [架构设计](design.md)、[预算与范围](scope-policy.md)、[源码调研](research.md)。

本轮方向：7保留衰减/置零并扩大同类范围；9保留缩小scale导致饱和；11、17幅值档及18放大256倍。非持久类优先全部已审同类目标；权重按全注意力o_proj覆盖全部层，KV只覆盖全部全注意力层的新写槽位，按实际字节预算。

已有B.2交付、截图和资格保持原身份；B.3开发原件独立记录，不继承旧资格。截图状态、活动窗口和释放脚本以任务表及状态文件为准，不从历史文档推断服务仍在运行。

[五项早期试点方案](pilot.md)、[首窗口](first-window-review.md)、[全层/末4层对照](range-comparison.md)仅作历史依据。最新候选分别列明CPU、无设备、实机和资格状态，不能交叉替代。
