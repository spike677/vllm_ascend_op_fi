# V01–V04 单项失败的审查与继续条件

依据最新兜底执行单：单项失败完成标准 clean、双 rank 审计归零后，继续不依赖它的项目。候选仍为 a04（源码清单 28300c007d4e39fbae5dea76f8e2c4335b2ba60695f9fff1baca37d94152f3b4）；本次只新增独立审查工具，不修改候选或已准备的窗口。

q03 使用真实视觉输入检查 matmul.accumulation_range。它含有与 c22/c23-r2 相同的 QMM 视图关联守卫。工具不会预先把它记为失败或通过；只有读取本次原件并核对以下条件后，才允许保留该失败并继续：

- 两个 rank 都是 B3_REAL_QMM_PAIR_UNPROVEN，且恰好是 27 个视觉 block 的 qkv/fc1，共54个目标拒绝，applied=consumed=0。
- 其余177个目标每个都实际写入、消费且计数相等，无其他失败。
- 16组恢复请求的回答和完整 logits 逐位等于本次基线，query 请求归属与实际请求一致。
- 标准 clean 成功，两 rank 审计归零；未发生自动重试。

共享路径失败、其他错误码、额外失败目标、恢复缺证或未运行项目，均不能通过这条继续分支。

完整审查仍只接受全部 COMPLETE。新增部分审查输出独立状态 V11_DEVELOPMENT_PARTIAL_REVIEW_FAILED_ITEM_PRESERVED，all_items_passed=false、qualification_granted=false，并列出失败原件及 SHA；不会给失败项补资格。后续独立窗口可以在该窗口关闭、封存审查完成后继续。

检查：本地9项 CPU 用例通过；124独立工具目录 regression-review-tools-r2 中13项通过，包括缺项、未知失败、单rank恢复失败、目标重复、消费不全和完整审查仍拒绝部分队列。当前尚未执行 v1.1 A2，实测结果另行登记。
