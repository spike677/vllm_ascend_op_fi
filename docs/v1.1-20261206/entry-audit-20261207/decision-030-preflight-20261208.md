# 2026-12-08：.86 审批撤回与 0.30 预检

负责人答复“调整方案后再审批”，随后提供 78c6e00d 与 62ecbb30 两份补充。提交 0a59a3b4 的准备包保留，不再作为可执行交付；没有发给黄区、没有安装或注入黄区。

1. ca63 A2 0.26 单一候选回归继续，已独立通过 R1 21、R2 8、logits 4，共 33/61；视觉正在新窗口运行。结果仅证明同环境稳定性。
2. 拉取 .86 同一 0.30 镜像，必须核对 ID 74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db。无设备、离线安装 ca63，报告分底座接口和 R1/R2 29 个名字的源码守卫。
3. ca63 的 0.30 已审键为 6 个：attention.backend、native.decoder、native.norm、quant.dynamic、quant.prepared、rope.attention。不能沿用“只有 5 个”的描述。
4. C23/C36/C37/C38 正式底座依据实际协议与身份，不以旧 vLLM 文件 SHA 作为全部名字的门禁。只读 survey 的 C23 source probe、各名字 evaluate、C17/C20 Engine 固定 SHA 分开核查；不能从前者推断所有 29 名拒绝。
5. 六个 control 契约只补 discovery_provider/evidence_sources/fault_target 文档标注；fixed_layer 不变，不做自动降级。C17 备选仅提案，须另批。
6. 若需候选修复，先报告真实拒绝与语义审查结论，按负责人条件出 ca64；涉及 C02/C23/C36/C37/C38 则 61 项全量重跑。当前 ca63 字节不变。
7. 0.30 A2 窗口须先完成驱动兼容评估和单独审批；不升级驱动固件，不自动启用。rc1、LATEST、L3 不变。

跨环境口径：当前第二环境故障名字实测通过 0；38 个契约均尚未有第二环境真实绑定证明。源码 MATCH/结构可接受只作为静态审查，不计实测复用率；.86 只读采集成功也不计故障复用。
