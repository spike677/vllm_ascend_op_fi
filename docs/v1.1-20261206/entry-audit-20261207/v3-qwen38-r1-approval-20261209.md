# V3 单独审批：Qwen4 镜像 + Qwen3.8 + V2 底座

状态：A2_DESIGN_PENDING_APPROVAL / B_IMPLEMENTATION_HELD。负责人新增附件936a7dbe要求先交组件模型设计，批准前不改产品。此前RunnerAdapter未提交草稿已另存并从产品工作树撤回。设计见 `a2-component-model-20261209/design.md`。A–F目标保留；A与B之间插入A2，之后B仍须CPU清单/结果及单独上卡审批。N1/N2独立继续。

## 固定范围

- 基于已推送 7c99e706 的 V1/只读改动准备独立 V3 候选，编号和全文件 SHA 在实现完成后固定；不覆盖 ca63/ca66 或 rc1。
- 使用镜像 sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7，Qwen3.8 W8A8，TP2、eager、MTP off、prefix off。R1 为 max-num-seqs=8，其他参数与原请求需求一致。
- 只抽取并适配步、帧、采样及logits行关联。原语、配方、handler、Consumption和Native不改。C23/C38先验证复用；如有差异，先报告，不扩大修复范围。
- 预期触及 C23/C36/C37/C38、C01/C02、C04/C05/C07；Prepared 路径 C06 若实际出现须单列审查，不能自动跳过。
- RunnerAdapter按实际runner类和函数身份选择，不能按版本号猜测。V1实现保持原行为并做等价回归；V2复用已核实的InputBatch、idx_mapping和状态槽事实。实际V2 execute_model仍接收scheduler_output.num_scheduled_tokens，不重做这层协议。C37源码契约由现有生成工具生成。

## 21 个名字（来自 ca63 R1 原件）

1. `activation.swiglu_precision`
2. `mlp.contribution_loss`
3. `norm.output_gain`
4. `projection.nonfinite`
5. `norm.variance_over`
6. `norm.variance_under`
7. `activation.bitflip_sign`
8. `activation.bitflip_exponent`
9. `activation.zero`
10. `activation.random`
11. `activation.precision`
12. `activation.nan`
13. `activation.inf`
14. `projection.input_attenuation`
15. `quant.scale_overestimate`
16. `quant.activation_requant`
17. `quant.saturation`
18. `quant.requant_path`
19. `quant.scale_transfer_corruption`
20. `quant.rounding_bias`
21. `quant.batch_scale_crowding`

## 验收

每项基线 → 正式 inject → 故障请求及真实消费 → query → 标准 clean → 恢复请求 → 双 rank 审计。c22 的 8 题 × 4/8 token、顺序、seed42 原样；B8 两轮各八请求按 choice index 对齐。每目标 applied=consumed>0、failed=0；字节恢复、hook 撤下、审计归零严格。clean 后本实例完整回答/logits 与基线逐位一致。与 c22 跨镜像数值差异另列，不能混成恢复失败。

CPU 负例：缺 rank、单 rank 拒绝、帧/请求行/状态槽错配、并发不明归属、未排空、恢复失败；身份或方法被替换时拒绝。B8 新 max-num-seqs 下先验证普通基线确定性。

卡 2/5 的 ATK 按最新授权可阻止，其他卡/不明归属进程不动。每窗≤7200秒、/home≥10GiB，原件 SHA、首错、进度均保存。单项失败 clean/审计通过后方能续项；共享恢复不明或缺 rank 停窗，不绕过。结束撤销隔离，记录恢复回执。

## 产出和预计工作量

固定候选清单/wheel/包 SHA、无设备结果、实际 21 项计数/效果/恢复/审计、V2 行映射负例、c22 数值差异表、独立复核与关闭回执。预计底座实现/CPU 4–8 小时、实机 1–2 小时 [INFERENCE]，按实际问题更新。不打标签、不切 LATEST、不授 L3、不向黄区安装。

## A–F执行依赖及产出

| 阶段 | 产出与完成条件 | 依赖/审批 |
|---|---|---|
| A | 从带SHA的证据生成当前状态与汇总；对账64功能/61契约累计/V0计划集合；Qwen4按公共组件列出阻塞及五问答案 | CPU已批准；历史报告保留原貌，当前表停止手填 |
| A2 | 组件接口、38契约拆分、原语适用条件、四组夹具、状态对账 | 设计已交付，等待负责人批准 |
| B / V3 | RunnerAdapter、V1等价及V2负例、C37生成契约、逐文件和分类行数清单 | A2批准后按接口恢复实现；硬件须另行批准 |
| B硬件 | 同候选在固定Qwen4镜像跑Qwen3.8：先比65项普查，再R1 21项完整循环，最后0.26受影响项回归 | B CPU清单/结果通过后报批；不开V0完整回归 |
| C | RoleMatcher候选/置信度/理由；JSON不能授予通过；Qwen3.8与原选点一致，Qwen4代理明确标注 | 当前仅设计；产品切换依赖A2批准与目标等价证明 |
| D / V4 | V2+RoleMatcher发现和有界确认；QSA KV/W4A8/MTP保持unknown | B、C及N2完成后单独报批 |
| E / M1 | 同候选的两模型A/B配置；prefix cache C单独设计失效及恢复 | 前序证据成立后；不能删现有拒绝条件 |
| F | 从契约依赖自动生成改动→契约→名字→证据效力和补测范围 | CPU可并行；工具不能自行迁移资格 |

每个阶段保留输入身份、首次错误和结果，不把计划/预测当成已完成。N1的同批与确定性开关尚待验证；N2提案尚未获准改门禁。V0由负责人手动开启，ATK按现行卡位授权处理。不打标签、不切LATEST、不授予L3。

上卡审批包还必须包含：V1逐点等价证明、缺rank/错帧/错行/未排空/空housekeeping负例、保护文件字节对比，以及C23/C38可复用的证据或明确缺口。硬件结果分别报告“底座适配后实际打开数量”和“预测可打开数量”，不能混计。
