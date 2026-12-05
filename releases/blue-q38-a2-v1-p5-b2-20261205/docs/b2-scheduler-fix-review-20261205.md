# B.2 调度拒绝修复审查

B.2 新增 pause(mode=wait) 后，控制回调抛异常分支没有释放已取得的暂停。r4 没有这一调度暂停，不受影响。原窗口 row14 在选点时因测试观测器残留被拒；原件 scheduler_paused=true 与源码及三项CPU复现一致。完整原件保留，未将本次失败改记通过。

修复只在 dcatpfi_tools。select 在改变 provider 状态之前执行；前置拒绝不会取得暂停。其结构化 rank 回包完整且 idle 已证明租约/绑定/KV归属清零时，允许显示未改动状态。未知原因、缺rank不宣称服务健康。已有session的重复inject在进入变更回调前拒绝，不暂停调度。

实际变更回调仍由本宿主的暂停包围。正常成功恢复调度；拒绝或异常时必须由实际全部rank idle审计，加未绑定/未开启状态与必要的字节恢复证明，决定是否恢复。未知rank、恢复不明保持隔离；不取得也不恢复别人的暂停。隔离回包指示clean或重启，health报告不可用。

CPU覆盖正常inject/clean、拒绝、回调超时、单rank拒绝、缺rank、其他控制器暂停、未知状态和回显。完整940项门禁通过（2项既有跳过）。实机同范围文本窗口已通过；row14开启后重复inject并立刻直连业务请求，随后正常clean。

对照使用安装包dcatpfi-effect baseline/measure/report。每一阶段由工具自身 suspend/close 移除包装；baseline之后增加真实双rank wrappers=0审计。原件保存后，exact_validation比较原四题共同fault阶段，当前新增的fault_tf不冒充源0495的历史数据；另外逐位比较baseline/fault/off/health的完整logits和hidden。原49项L3原身份不变，经审查迁移沿用。LATEST不切换。


最终文本窗口：2026-12-05 北京时间18:31:21–18:49:54，共 1113.36 秒；36项入口均通过。18.api_half和row14均由安装包dcatpfi-effect完成原四题零容差对照，baseline/fault/off/health的完整logits与hidden逐位一致，双rank审计归零。row14重复inject exit 4 后业务请求正常完成，scheduler_paused=false。原件归档SHA256：0f809224cfb018a45804393757913072f78a2639a9661c37e7b652a869522978。

本轮耗时：vLLM启动192.10秒，宿主启动至就绪270.41秒（其中configure 128.33秒），两次list各约1.07秒；row14 inject/clean为141.80/27.74秒，18为103.34/21.43秒。inject仍执行实时准入，本次未减少这些检查。
