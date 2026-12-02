# 冻结候选影响分析

候选源码提交 `423f4da90bb70c9b82e32e14f1579d896d2b43bb`，尚未冻结，B8 三循环在复测。产品身份候选 `57943a09c8773838b1e39b34f2e13cc32ece371229b3c6e03972d77d11ce43fd`，定义见 implementation-candidate-423f4da9.json。

## 运行时范围

对照 c6d7f450，457 个原机制/宿主/Worker 文件中 450 个逐字节相同。7 个已批准变化为：

- product_host.py、persistent_product_host.py：恢复和解绑完成、Worker 身份不变后，同 owner 重开；仍拒绝残留和身份变化。
- approved_external_names.py：第 28 行只增加已批准的一条 canonical 名称映射。
- catalog.py、delivery_scope.py、engines/approved_quant_variants.py、sites/approved_quant.py：固定 k=3 命名变体接线。新增 engines/mantissa3.py；旧 FP16 行为保留。

完整逐文件 SHA 见 freeze-byte-comparison-423f4da9.json。以上共享路径变化都要求最终身份 49 项回归；不能沿用历史开发通过数充当最终资格。

## 安装的审查与登记组件

dcatpfi_tools 是产品身份的一部分，不把审查器冒充可随意变更的窗口工具。

| 文件 | 影响 |
|---|---|
| consistency_gate.py、records.py | 从有 SHA 的原件重算三循环、跨进程、覆盖和恢复，不接受孤立 PASSED 标志 |
| effect_consistency.py | 完整 hidden/logits/实际命中一致性；只接受明确范围内的 KV、Batch、视觉、采样等证据，不豁免真实数值差异 |
| effect_recovery.py、hidden_rows.py | 完整逐请求 hidden 区间比较；全覆盖、无重叠、形状/dtype/SHA/非有限计数不符拒绝；没有新字段的旧原件仍按旧证据严格审查 |
| service_baseline.py | 验证服务基线与收尾的原件 SHA、Worker/实现/工具/profile/刺激身份，以及 CPU 缓存清零；第一循环强制 TF，跨进程仅一循环 |
| frozen_identity.py | 产品清单与窗口工具清单分开，实际 Native ELF 字节纳入产品身份 |
| metadata.json | 固定命名变体、触发范围和历史 E0 说明；本身不授予执行资格 |

这些变更不会修改模型计算、故障租约或恢复实现，但会影响最终证据是否被接受，因此冻结后更改它们同样要重新做全部 49 项。

## 窗口工具

experiments、非安装 tools、tests 单列 tool_manifest_sha256。服务基线只采一次并在关闭时复核；fault_tf 只在第一个循环采；跨进程仅一循环。全部阶段的完整 logits/hidden 比较与命中约束保留。B8 保留八个真实引擎请求的自然调度与单请求负例。工具审查逻辑变化必须重新审原件，采集逻辑变化必须重跑受影响 profile。

## 已完成的安装与构建检查

三个 wheel 已在固定 A2 镜像内无设备、无网络、无模型安装。install-423f4da9-check.json 为 passed=true；449 个已安装 Python/JSON 文件与提交源码逐字节一致，三个 CLI 入口来自新安装目录。额外核对 wheel 全部 527 个已安装源码/数据文件，均被 652 文件的产品身份清单覆盖；没有以 tools 路径漏出产品身份。

Native 仅构建/复制实际制品，不因此授予 NPU 资格：postwrite SHA d9aa0d94…ce274；hccl_quant SHA e8180591…0e11；hccl_observe SHA dad469b5…1676。完整 SHA、编译命令、依赖身份见 native-freeze-build.json 和其引用的原始 native-build.json。

CPU 门禁 538 项：536 通过、2 项既定理由跳过。后续仍需 B8 复测结论、冻结后的全项及跨进程实机结果、L3/CFE/dcat/P5；当前不得交付成最终合格版本。
