# 第一批实现与 c22 验收进展

## v1.1 a03

CPU 188 项、无设备独立安装 188 项均通过。安装检查只加载 wheel，未从源码根目录导入产品。源码清单 SHA 为 `6bcef6bea1176a849fceff8a2c184e941a3816e81081d1ba32ea96153547c4b5`。未上 A2，不授予资格。

V01 保留原11项源码约束及原拒绝条件，新增 MLA 实际0.26源码约束。V02 的只读 Runtime 不装分发器、不开放 enable；Native dlopen/dlsym 在子进程执行，不调用开关或计算符号。V03 从 c22 逐字节提取固定 resolver 作 oracle，在同一真实 Worker 上比较67项的对象身份、路径、参数、消费者描述；CPU夹具相等不能替代尚待执行的 A2 对照。

V04 只开放结构检查通过的 V2-Lite TP2、EP关闭组合中的18/22/39。MLA RoPE使用实际 Q 与 fused-KV 的 cos/sin 输入链，复制私有输入，不改共享位置表、不重放算子。B.3语义保持固定：18为输出gain256、22为位置偏移4095、39为累加精度变体；旧版18减半、22偏移1等只作为历史证据，不把新旧参数称为一致。

## 冻结 c22 验收

源码清单保持 `72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458`。

- a01：启动shell端口没有传进Docker exec环境，第一条show连接被拒，无注入；工具修正后用独立a02重跑。
- a02：norm.output_gain、weight.requant_bias各8个owner循环取证完成。各16条请求有回答变化，恢复回答和完整logits一致；trace、消费与审计通过。仍待安装身份和负例独立审查，登记数为0。
- a02 KV：int4.token_post的CPU参考与NPU replacement哈希不同，出现REFERENCE_MISMATCH。rank0失败192次、写入0；rank1失败189次、写入/消费/恢复3次；容量未耗尽。clean与最终双rank审计归零。当前缺原始张量数值，尚不能把差异定性为数值精度或实现错误。该项不登记，不放宽逐位比较。
- 第26行：bootstrap在两个rank报告B3_ACCEPTANCE_EVIDENCE_IMPLEMENTATION_PENDING；c22含日常执行/恢复但无对应验收trace。已向负责人提交处置选项，冻结包不加名单。
- a03：只继续其余4项和负例，c22 wheel与机制原字节不变。控制负例只在专用实例空闲、审计归零时执行；不会在活动故障期间改环境。

每个窗口最多2小时、启动前/home至少10GiB、卡2/5有界隔离、保留gyl_test检查与所有原件。新旧候选分开；不打标签、不改LATEST。
