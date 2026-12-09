# A阶段事实对账及五问

当前统计统一由 `tools/generate_current_evidence_state.py` 读取 `current-evidence-index.json` 中固定SHA的复核文件生成。输出为 `implementation-state.json`、`a2-65-progress.json`、`current-evidence-summary-20261209.md`。旧状态逐字节保存在 `implementation-state-before-af-20261209.json`，里面的历史指令不再是当前授权。历史报告本身不改写。

`--check` 检查输出是否与证据一致；证据SHA改变、同候选混入其他包、公开名集合不全时失败。执行器的COMPLETED不能计为独立复核通过。后续只追加原件/复核及索引，再重新生成当前表；不得手填通过数。当前65项表不再复制历史中文乱码的解释字段，原文保留在旧报告中。

64项是c23-r2的历史日常功能集合；61项是排除alias_write_loss、两个misdirect和第39行的契约集合；ca63已单包通过同一61项。升级后V0尚未启动，61仅为计划集合。两份日常原始review目前没有在当前工作树找到，本轮使用已归档带身份的历史汇总，尚未重新复核它们的原始数值；这项限制写进生成表。

## 附件cf344cf6的五问

1. **旧实现复用什么？** 原语、配方、handler、Consumption和Native本轮全部保持原文件或原AST，不按65个名字分别重写。可复用实现不等于已经可开启；实际开启仍依赖现场契约。逐名集合见自动生成表。
2. **公共改动在哪里？** C36的执行步、准备后请求行及采样关联进入RunnerAdapter；V1流程保持，V2按实际类/函数选择。C37使用源码契约生成工具和现有宿主身份验证。C23真实TP组与C38标准clean/fence/audit先保持，若CPU/现场证明不能复用，单列具体差异。
3. **组件影响哪些名字？** 自动表分别列出C36/C37、角色、新机制审查、Native、模型前提。C36/C37共同阻塞58项，两个集合重叠，不能相加成116项；不能把“29项预计要改代码”解释为29个独立补丁。其余7项为视觉前提5、row26几何1、B8同批前提1。
4. **改动怎样决定补测？** 由契约目录依赖生成影响清单，RunnerAdapter覆盖公共底座，不能迁移旧包资格；本轮硬件先65项普查对比，再R1 21项日常完整循环，最后0.26受影响项回归。CPU结果及逐文件清单齐备后另行报批。F工具将输出证据有效范围，但不自行授予资格。
5. **还缺什么？** V2实际prepared batch/状态槽到logits的关联、采样期间compute_logits的顺序证明；新镜像C37函数身份；C23/C38现场复用证明。Qwen4另有gated norm/MoE角色代理、QSA KV与W4A8生命周期、新Native适用性等问题，RoleMatcher只能给候选，不能凭匹配分数把unknown改成可用。

## 源码核对纠正

实际固定镜像V2的 `execute_model` 仍使用 `scheduler_output.num_scheduled_tokens`。差别主要在准备后的InputBatch/状态槽和采样阶段计算logits；不是整个scheduler入口消失。真实runner还可能为LM-head TP补齐logits行，未证明的padding不能当作请求行；本轮保留拒绝，待明确配置和实际证据。

N1已经定位本样本最早可见差异到第0层 `moe_forward_shared`，未定位内部kernel；QSA输入已不同，不能由其输出差异归因QSA。N2阈值未获批，恢复标准不变。
