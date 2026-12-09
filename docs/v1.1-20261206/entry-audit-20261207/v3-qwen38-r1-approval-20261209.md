# V3 单独审批：Qwen4 镜像 + Qwen3.8 + V2 底座

状态：REVISION_REQUESTED（负责人回复“调整方案后再审批”）。以下为待修订原稿，尚未获准实施；具体调整内容待负责人补充，不将本次回复视为范围授权。N1 只读定位继续，不等待本审批。

## 固定范围

- 基于已推送 7c99e706 的 V1/只读改动准备独立 V3 候选，编号和全文件 SHA 在实现完成后固定；不覆盖 ca63/ca66 或 rc1。
- 使用镜像 sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7，Qwen3.8 W8A8，TP2、eager、MTP off、prefix off。R1 为 max-num-seqs=8，其他参数与原请求需求一致。
- 只适配 V2 帧/请求行/状态槽、双 rank 控制和排空、共享生命周期接线，模块/量化契约实际绑定；不改变原语数学、参数、Native 20/26/41，也不开放历史阻塞项。
- 预期触及 C23/C36/C37/C38、C01/C02、C04/C05/C07；Prepared 路径 C06 若实际出现须单列审查，不能自动跳过。
- 计划用独立 V2 协议文件，最小接入 foundation_binding、frame_evidence、contract_runtime、contract_observer、module/quant 接线。审批后列逐文件差异、CPU 负例、固定候选再上卡。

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

请批准本 V3 实现及 A2 21 项注入回归范围。Qwen4 的 N1/N2 独立推进，V4 等其完成并获批。
