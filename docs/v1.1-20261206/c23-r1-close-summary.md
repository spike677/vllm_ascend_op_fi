# c23-r1 阶段收尾

a09/a10/a11 合计 45 项完整原件通过独立审查、3 项失败、17 项未运行。正式登记 0。a11 的 15 项已逐项重放审查；窗口结束审计归零、隔离撤销，原件清单 SHA a9d8e00f868638e7d25daa9ebcaf80974484949bd0bad7f097041c3859c509a2，独立历史复核 SHA cfd1f57d12b847d96d2f244ab871d7a2751384282a407c47fac85dcbff355dd3。

三个失败分别是：matmul.accumulation_range 纯文本题没有执行视觉目标；kv.misdirect.cross_block 的非有限回包没有 usage，被工具误报长度未过阈值；weight.precision 的 INT8 NZ 验收参考输入布局不符，两个 rank 写入前拒绝。前两项修工具和 profile，第三项只修验收私有参考输入。全部原件保留，不改已运行候选。

full-c23-r2 已完成本地和独立无设备 CPU 191/191。a14 已启动 30 项日常逐位对照，之后 a15–a18 重做全部 65 项 L3，r1 已通过记录不迁移。c22 截图及 LATEST 不变。

V4 7-token 档案、三条 post-prepare 契约及下一窗口观测单已完成。NaN 核查也已完成：原字节传递及 clone 保持位模式，固定栈 where 会改变部分 NaN payload；参考补齐既有 where 链，真实写入和恢复仍严格比较字节。
