# MTP 与派生状态追踪：只读设计

2026-12-09 负责人批准准备与设计，未实现、未开启 MTP 注入。黄区 .86/.87 的六类实际配置均为 UNKNOWN；按负责人补充，不再等待配置回传，先核对固定镜像中的配置定义。源码默认值不代表黄区实际值。

## 已核实事实

蓝区模型 `/home/dcat-q38-full-20261201/qwen4-s0-20261208/model` 的 config 有 `text_config.mtp_num_hidden_layers=1`，嵌套 `mtp.num_hidden_layers=1`；量化描述含 797 条 `mtp` 名字。实际权重索引也有 `mtp.layers.0.*`、`mtp.pre_fc_norm_embedding.weight`，不能把“模型有 MTP 权重”说成“服务已开启 MTP”。文件 SHA 和索引明细见 `mtp-readonly-facts-20261209.json`。

固定镜像为 `sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7`。已停止的 w02 容器中提取的源码、SHA 回执已归档；提取不会启动模型。首次按 site-packages 路径查找失败，随后按原件中的 `/vllm-workspace` 正确路径提取，首次记录保留。

配置定义：`CacheConfig.enable_prefix_caching=True`；`kv_offloading_size=None`；`KVTransferConfig.kv_connector=None`、`kv_role=None`；`ParallelConfig.pipeline_parallel_size=1`、`nnodes=1`。`SpeculativeConfig.method` 和 `num_speculative_tokens` 字段默认为 None，配置构建时还会推导或校验，不能将字段默认值当作运行值。当前 V3 显式关闭 prefix、未配置 MTP。黄区配置保持 UNKNOWN。

## 固定源码中的映射与恢复边界

- `GPUModelRunner` 构建 InputBatch 时，由 `req_ids → idx_mapping → req_state` 关联请求，按 `num_draft_tokens_per_req` 生成 `cu_num_logits`、`expanded_idx_mapping`、`expanded_local_pos`。一个请求可能对应多行 logits，不能继续假定一行一个请求。输入行数小于验证 logits 行数时源码会拒绝。
- `GPUModelRunner.draft_context()` 独立 workspace lane，并用 single_pp_stage 运行 drafter。target 与 draft 必须按实际上下文/模型对象身份划分，不能只按模块名字是否含 mtp 判断。
- `NPUModelRunner` 的采样分支在 `input_batch.num_draft_tokens > 0` 且存在拒绝采样器时调用 `rejection_sampler(logits, input_batch, speculator.draft_logits)`，返回 `num_sampled`、`num_rejected`。`RejectionSampler` 还处理 placeholder 草稿行，不能把其存在当作真实草稿消费。
- `Scheduler` 按请求的 accepted/rejected 数回退 `num_computed_tokens` 和异步 output placeholders，stale 输出不能再回退。这里是逻辑长度回退，**不是 KV 字节擦除证明**。物理槽位是否失效、复用前是否覆盖，须由后端事件及页代际证明，不能从长度变化推断。
- Ascend 的 MTP speculator 继承 `AscendTargetDependentARSpeculator` 和 upstream `MTPSpeculator`；模型适配层会把量化描述的本地 `mtp.layers.0` 重映射到运行时层号。其专用后端回滚和异步完成事件还需沿父类补充核查；本稿不宣称已证明 MTP 恢复。

## SpeculativeFrame 接口草案

建议新增 Runner 的正交子维度 `SpeculativeFrame`，复用现有帧与消费证明，不改原语。

`begin(frame_id, runner_identity, boot_id, owner, generation, rank, stage, phase)`：phase 为 target_prefill / target_verify / draft_propose / rejection / housekeeping。实际模型对象、调度步、请求状态槽及槽代际共同证明 phase。

`map_rows()` 返回每行：request_id、request_generation、state_slot、logical_position、token_row、logits_row、proposal_id、proposal_position、valid/padding/placeholder、target_or_draft、provisional/accepted/rejected。行号来自 InputBatch 的映射及采样回执，禁用模糊推断；各 rank 映射摘要须一致。

`sampling_result()` 记录 proposed / verified / accepted / rejected 数、拒绝边界、最终输出行。异步回执必须带请求及帧代际，迟到或重复回执不改变新请求。

`cache_transition()` 把 provisional KV 的提交、回退、失效及复用链接到下述生命周期账本。`end()` 要求帧闭合、真实消费者证据完整、没有未归属行。缺 rank、空 housekeeping、行错配、stale 结果、padding 和未知 phase 均不能获准写入。

第一期只注入目标模型的已证明路径，draft_propose、padding、placeholder 明确排除。target_verify 是目标模型对提案的验证，不等于草稿模型前向；其未提交行仍是 provisional 状态，必须记入账本，不能因名字叫 target 就免除回滚证明。尚未证明行归属的机制保持 unknown。权重与 KV 等持久机制只有在派生状态能完整恢复或失效后才准入。

第二期单独设计草稿路径故障。指标至少包含 proposed / verified / accepted、接受率分母定义、耗时和吞吐；接受率变化作为效果，输出正确性作为独立检查。贪心配置也须先证明 target 和拒绝采样实现满足对照假设，不能预先承诺所有输出不变。

## 派生状态生命周期

建议新增横跨组件的 `StateLifecycle` 维度；AttentionCache 实现页和槽位部分，SharedControl 负责分布式排空与确认，Runner/SpeculativeFrame 提供请求、stage 和提交边界。单纯扩充 AttentionCache 无法覆盖 PP 中间激活、跨实例传输和宿主副本。

每个节点键为 `(deployment, instance, rank, stage, allocation_id, allocation_generation, region)`；owner/generation 是故障会话，不等于 allocation 代际。记录 parent_id、派生原因、有效 token 区间、共享引用、所在设备/宿主/外存、传输 ID、写入/读取 fence、恢复方式、污染代际。

接口：`register_origin`、`derive/share`、`export_begin/export_ack`、`import_begin/import_ack`、`commit`、`rollback/invalidate`、`release`、`drain(epoch)`、`restore_or_invalidate`、`audit(epoch)`。登记必须在副本可被读取前完成；失联或登记失败时暂停相关新读取，不能漏记后继续。

| 场景 | 必须登记 | clean 完成条件 |
|---|---|---|
| prefix cache | 共享页及所有引用/哈希索引 | 恢复仍独占且代际一致的页；或撤销索引、拒绝命中并等待引用归零后重算 |
| MTP | 草稿和验证 provisional 槽、接受/拒绝边界 | 被拒绝槽的逻辑失效有后端证明，复用前覆盖；接受的派生数据纳入恢复/失效 |
| KV 外存 | 导出 CPU/SSD 副本、换入请求及版本 | 先阻止旧代际换入，再恢复或作废所有副本；不能仅恢复设备页 |
| PD | producer、传输中数据、consumer 副本、接收确认 | 两端和在途链路均确认恢复/作废；迟到旧代际传输被拒绝 |
| PP/多机 | stage 中间激活、KV、消息及 rank 组 | 全部参与者排空并报告一致 epoch，缺任何参与者即 recovery_required |

clean 顺序：冻结该会话新写入及派生 → 全参与者排空并获取 fence → 封闭派生图 → 恢复或失效全部可达节点 → 阻止旧代际复活 → 收集各端确认 → 审计零未决节点 → 恢复服务。保持首次错误；不能恢复/失效或缺端确认时隔离受影响服务。删除逻辑记录不构成恢复。

设计验证：共享页多引用、迟到换入、丢失 ACK、重复 ACK、请求 ID 复用、rollback 后槽复用、故障期间分叉传播、clean 与导出竞争、PP 单 stage 超时、跨 rank 单边失败。先 CPU 状态机，再按获批窗口验证。此稿不实现，不删除现有 prefix/MTP 拒绝条件。
