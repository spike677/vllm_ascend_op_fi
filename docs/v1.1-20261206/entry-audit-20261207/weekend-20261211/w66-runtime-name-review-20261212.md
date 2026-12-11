# w66 初始化接线审查

Qwen4 TP2，候选 p3-core-qwen-live-r5-20261212，完整窗口 621.62 秒。两个 rank 均在开启前返回 M2_VARIANT_COMPOSITION_REVIEW_REQUIRED:None；没有注入。原件已归档并逐文件校验，服务正常关闭，窗口隔离已撤销。周末卡位预约继续。

根因是 Runtime 遍历 RECIPES 原始定义时，没有把字典键中的变体名称传给 ComponentRegistry.preflight。协议单测传的是带 name 的 recipe()，因此未覆盖此真实初始化边界。提交 79e98701 用局部副本携带精确名称，不改全局定义，不扩大名单。新增 Runtime→真实 preflight 的正负例；与设备分支及生命周期测试共 31 项通过。完整候选检查继续。

w64 初次、w65 有原因重试、w66 重建已使用完本条验证线额度。本周末不再重开 MoE 输出项。CPU 修复不构成 NPU 通过；继续 QSA、GDN、router 和 C 批任务。
