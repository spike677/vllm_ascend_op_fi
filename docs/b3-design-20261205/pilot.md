# 第2步四项试点执行设计（未启动）

前置：第1步设计批准；负责人明确结束截图并完成当前行clean、审计归零、释放卡2/5。不得远程停止截图服务来抢窗口。单窗口不超过3小时；启动前/home不少于10GiB；原件记SHA，有界隔离窗口结束撤销。全模型权重快照预算是额外资源条件，不以10GiB磁盘余量替代。

顺序：不占卡CPU → 预算核对 → 独立B.3安装检查 → 18.api_half → 第3行 → 第2行 → 第14行。先用瞬态项证明快路，再进入有持久恢复风险的项。四项都用daily；验收观察器只在测评阶段显式开启。8-token配置列为开发范围，不登记。

| 代表 | 固定候选 | 短请求验收 | 额外检查 |
|---|---|---|---|
| 18.api_half | 全部审定Norm输出所有有效元素×0.5，包含已审融合Q/K，不改视觉塔 | 同seed/temp0、同prompt的4和8token，比较真实生成token和文本；不只看NLL | 正常和拒绝后的业务请求都可继续；排空/解绑后逐位恢复 |
| 3.act_fn_output_mantissa3_round | 全部SwiGLU输出k=3 nearest-even，所有有效行/通道 | 保留k=3命名，若短文本无差异如实记未达强效果；不得临时改k=0冒充 | 穷举BF16位模式CPU；日常/验收同值；热路径无CPU参考 |
| external.row2_faulty_requant | 已审全部INT8 QMM权重执行+64后clamp[-128,127]，只写一次 | 4/8token变化或允许的非有限结果；必须证明权重机制仍是重量化偏移 | 写前全量物理快照预算；两rank全部恢复、派生副本一致；逐层写失败回滚负例 |
| external.row14_int8_token_post | 16层full attention真实K，新写slot INT8 per-token后写回 | post格式和一步误差边界不改；若已满范围仍无短文本变化，明确失败，不人为引入pre饱和 | 请求结束释放屏障、页代际、未目标KV不变；已写后单rank证据不足走标准恢复 |

试点记录为一张表：每项B.2/B.3版本和配方SHA、目标数/字节、inject秒、clean秒、TTFT、每请求总秒/实际生成token数/总吞吐、decode吞吐（单独分母）、原4题ΔNLL/PPL、短请求baseline/fault/restored文本和token IDs、非有限位置、全rank计数、恢复和审计。测评关闭和开启时的耗时分别报告。

B.2对照：已有日志中row2 inject159.63秒、测评measure100.40秒；row11/row9测评每请求约103秒，8请求约14分钟。这些是不同机制的观察，不能拿row11速度当row3的同条件对照。四代表的匹配B.2样本从已留原件提取；缺项标缺，不占截图卡补跑。pilot开始前锁定同prompt/tokenizer/seed/并行配置；当前4-token公共prompt含<think>等前缀，变化与任务答错分别报告，4 token不足显示答案时8 token仍可能不足，不宣称“回答错误”已证明。

流程：读-only身份/预算 → 无注入baseline（至少3次，核对稳定性）→ inject → 无测评短请求4/8各3次计时 → measure阶段原4题（显式baseline安排于inject前，fault后再clean/report）→ clean → off/health → 审计归零。为了避免测评baseline干扰纯性能，完整次序为：纯业务baseline、测评baseline并暂停观察、inject、纯业务fault计时、开启测评measure、clean、纯业务restored、测评report。确认测评观察已暂停后才计纯性能。

A2成功必须含恢复成功、无引擎崩溃、失败不挂死、功能语义成立；性能和强效果单列，不拿一项替代另一项。测评结果FAULT_COMPLETE只是故障阶段结束，必须clean+report结束才算完整。效果为非有限时保留完整logits证据，概率JSON失败不能作为服务正常的证明；先修structured非有限处理后才允许此类通过。

失败只保留原件、按A/B/C处理并定位，不自动降低门槛或改配方；不能安全恢复时隔离并停止本窗口后续项。恢复成功则可继续其他独立代表。试点结果给负责人确认后才全面铺开；本稿没有启动脚本，也没有NPU作业。
