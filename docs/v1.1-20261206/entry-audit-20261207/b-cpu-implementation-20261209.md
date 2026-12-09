# B 阶段执行记录

负责人批准 A2（659d0fb4），本批只做 CPU 实现。批准原文为附件 `3a166787-0bb5-4433-812a-f38ca371fd62`；取代此前 V3、A2、ATK 的零散安排。

## 当前范围

- 九维组件接口和 SharedControl；Runner 之外只登记现有实现的元数据。
- Runner 以接口事实和生成的 C37 源码契约选择；V1 一次性迁移，Runtime 不保留直接包装路径。Consumption 保持原字节。
- V2 单列 prepare、sample 入口保存的 batch、LM-head 补齐行及额外 prompt-logprob 调用。空 housekeeping 不增加 collective；行或帧拒绝在固定边界汇总全部 rank。
- 离线 TargetSpec / RoleMatcher 与旧目标集合逐项对照，不切换配方和 model_roles。
- 离线影响工具 F 生成受影响契约、名字和补测范围。产品不增加外部依赖，不 import ATK。

## 验证与审批

完成后提交逐文件差异、受保护代码字节证明、V1 AST/行为对照、V2 正负例、源码契约负例、目标等价报告和 F 补测范围，再申请 V3 上卡。本批没有上卡授权。

Native 新 CANN 重编及四项实测单列审批。N1 第三窗口已单独批准并执行，在上游 QSA 确定性门禁处失败，已关闭；见 n1-w03-result-20261209.md。N2 和原语算子级回归只做提案。V0 手动，不打标签，不切 LATEST，不授予 L3。

## 进度

本批 CPU 范围完成，待 V3 上卡审批。720 个用例覆盖完成（本地 716，通过镜像补齐 4）；10 个产品文件新增/修改、155 个原有文件字节不变。0.26 真实 Worker 无设备导入未通过，保留首错并列为实机前置核对，不计为通过。完整结果、限制、逐文件清单和候选 SHA 见 [B CPU 交付](b-cpu-review-20261209.md)。
