# 视觉矩阵关联缺口：等待范围确认

当前产品仍是 full-c23-r2 / 4911067b，未应用本补丁。64 项已独立复核通过；a18 已完成其余14项并正常关闭，双 rank 审计归零、隔离撤销，失败原件和全部通过原件均已封存。原 65 项冻结条件不满足，不能发布 rc1.1。

## 实机与 CPU 证据

真实视觉请求已执行。每个 rank 的231个目标中，177个目标有trace，applied=consumed=restored=2114、trace failed=0；其余54个为27个视觉block的qkv/linear_fc1，query逐目标 applied=consumed=0、failed=4，第一失败 B3_REAL_QMM_PAIR_UNPROVEN。不能只看trace的 failed=0 就称整项通过。

已安装 vllm-ascend 的 W8A8_DYNAMIC apply 在 pertoken_scale.dim()==2 时，对量化结果和scale分别 squeeze(dim=1)，再传入 QMM。产品 quant.py 的 same() 却要求形状和stride与squeeze之前相同，合法共享存储的视图也被拒绝。单独CPU进程使用已安装产品复现：[4,64]通过，[4,1,64]经框架相同squeeze后拒绝；不加载模型、不使用NPU、不修改服务。CPU回执见 matmul-visual-squeeze-cpu.json；复现脚本为 experiments/b3_release_20261206/diagnose_visual_qmm_squeeze.py，脚本 SHA256 70a9a7eaad87e4bce10e7ba6b5249587fb33918959069c6b153b9867e347031e。

原件：a18/executor-0-failed.json、pause-0-audit.json、acceptance-c23/matmul_accumulation_range/。定性审查 SHA bdd52a8d5cfdd7659108c94b456817005cf555916b9cb18cedd19532b43f6ca7；续跑决定 SHA e316a06cb14ce410cf36e5518084d8ff937b25198c42fc761c95e428f09e4d8c。

## 最小拟议修改（尚未应用）

只修改 fault_injection/b3/quant.py 的 accumulation_range 关联判断；保留原始形状匹配，只额外接受框架已经审定的 q=[T,1,K]、scale=[T,1] 同时 squeeze(1) 后的精确视图。仍逐一检查对象的设备、dtype、数据地址、形状、stride。复制张量、错误stride、部分行、错误轴均拒绝。不改其他handler、数学、目标范围、恢复或Native。补丁见 matmul-visual-squeeze-proposal.patch。

c22 与当前 r2 的 same() 函数 AST、QMM 形状关联条件完全相同，这个缺口不是本次验收参考修正新引入的；此前第39行的文本请求没有覆盖这些视觉分支。已完成的30项日常逐位对照仍成立，但不能外推到此视觉分支。

这是日常和验收共用的关联路径，不属于“只修验收证据”的既有授权范围。需要负责人明确同意后才能应用。不能声称这次修复在视觉第39行上与旧包日常行为逐位相同：旧包拒绝54个目标，新包才实际注入它们。

## 批准后的验证及身份

补真实shape与伪造视图的CPU正负例；在新候选先测视觉第39行的231目标、两个rank、原8题4/8 token、消费/恢复和审计；文本原路径逐位不变。其余共享接线路径做回归。按已确定的包身份规则，若新候选进入统一65项L3，全部65项在新身份重跑，不迁移这次r2资格。其余14项现已全部通过独立审查；没有新增缺口。批准后再出候选，避免逐个改包。

最终发行说明必须写明日常关联修复的范围；原来的“只修验收证据路径”表述不再适用于包含此补丁的新包。截图原件与旧标签继续保持原样。
