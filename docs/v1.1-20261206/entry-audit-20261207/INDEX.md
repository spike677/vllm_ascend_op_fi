# 共享契约 A 批检查点

蓝区A2 TP2的C23/C36/C37/C38已在ca14完成绑定并独立复核；四profile标准空clean前后完整logits一致，双rank审计归零，窗口关闭。本地CPU395项通过、3项转镜像验证；无设备398/398通过，完整绑定4/38。B/C数值与存储契约仍未完成，不把底座绑定当作65名可注入或L3通过。

- [A2当前绑定样例](a2-foundation-binding-sample.json)与[实机复核](ca14-protocol-review.json)。
- [A2真实只读普查输出样例](a2-readonly-output-sample.json)：来自ca05，明确标注历史身份，不迁移为ca14资格。
- [TP1/4/8+EP逐项CPU状态](cpu-topology-65-states.json)：合成证明只用于规则测试。
- [黄区取件校验和命令](yellow87-readonly-commands.md)：kit-a4独立只读工具，.87现场尚未验证。
- [B/C的N-rank计划](bc-n-rank-plan.md)、[影响分析](a-impact-review.md)、[实现边界](foundation-binding-implementation.md)、[字节比较](ca14-byte-comparison.json)。

原SHA256SUMS和audit-verification.json保留为实施前快照；当前文档清单见implementation-SHA256SUMS。ca04部分C23曾被误计为完整绑定，已更正为0。ca09、ca13失败原件保留且不计通过。rc1、标签和LATEST不变。
