# P5-B.2：49 项 TP 假设（候选）

全部49项的冻结技术约束是TP2。下表区分显式TP2实现与仍须验证的分片语义；“未找到硬编码”不等于TP4可用。今晚不做TP4实机，不改变已发布资格。

| 机制 | 类型 | 实现/验证边界 |
|---|---|---|
| external.row2_faulty_requant | 行列切分持久权重 | 实际量化权重/scale分片、派生副本和全rank字节恢复 |
| external.row2_param_perturb | 行列切分持久权重 | 实际量化权重/scale分片、派生副本和全rank字节恢复 |
| 3.act_fn_output_mantissa3_round | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| external.row6_rope_clip4096 | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| external.module_input_gain | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| external.mlp_output_rows | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| external.quant_result_saturation | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| quant.batch_shared_scale | 批内共享型 | TP组与同一步调度请求行归属，B8与serial canary |
| 10.qmm_pertoken_scale_gain | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| 11.faulty_requant_half | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| external.row12_lm_head_weight | 词表切分型 | LM-head 词表归属/非持有 rank；分片宽度和全词表输出不能从 TP2 外推 |
| external.row14_int8_token_post | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| external.row14_int8_head_post | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| external.row14_fp8_token_post | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| external.row14_fp8_head_post | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| external.row14_int8_token_pre_saturating | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| external.row14_int8_head_pre_saturating | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| external.row14_fp8_token_pre_saturating | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| external.row14_fp8_head_pre_saturating | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| 15.alias_detach | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| external.conv3d_compute_downcast | 视觉张量 | 当前资格TP2；视觉模块是否复制需现场组与切分证据，不能由名称推断 |
| 17.spatial_padding | 视觉张量 | 当前资格TP2；视觉模块是否复制需现场组与切分证据，不能由名称推断 |
| external.conv3d_output_gain | 视觉张量 | 当前资格TP2；视觉模块是否复制需现场组与切分证据，不能由名称推断 |
| 18.api_half | 复制或局部分片 | 当前资格TP2；需核对Norm/采样实际分片和各rank消费者 |
| external.row19_bf16_reverse_splitk | 词表切分型 | LM-head 词表归属/非持有 rank；分片宽度和全词表输出不能从 TP2 外推 |
| 20.buffer_substitute | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| 20.operator_input_precision_transform | 视觉张量 | 当前资格TP2；视觉模块是否复制需现场组与切分证据，不能由名称推断 |
| external.row21_param_perturb | 行列切分持久权重 | 实际量化权重/scale分片、派生副本和全rank字节恢复 |
| 22.wrong_row | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| 39.output_proxy | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| external.row24_exponential_noise | 采样阶段噪声 | exponential_noise 临时张量；核对采样 rank、词表聚合与 RNG 顺序，不是持久权重 |
| 26.fia_destination | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| 28.fia.query_partition_proxy | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| 18.variance_over4 | 复制或局部分片 | 当前资格TP2；需核对Norm/采样实际分片和各rank消费者 |
| 18.variance_under4 | 复制或局部分片 | 当前资格TP2；需核对Norm/采样实际分片和各rank消费者 |
| 31.scale_transfer_break | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| 31.dequant_requant_path | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| 32.conv3d_input_e4m3range_fakequant | 视觉张量 | 当前资格TP2；视觉模块是否复制需现场组与切分证据，不能由名称推断 |
| external.conv3d_internal_recompute | 视觉张量 | 当前资格TP2；视觉模块是否复制需现场组与切分证据，不能由名称推断 |
| external.row37_rounding_trunc | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| external.row38_entry_int8 | 通信型 | collective38.py 显式 world_size=2、ranks=[0,1]；原生变体也使用相同组 |
| external.row38_hccl_int8 | 通信型 | collective38.py 显式 world_size=2、ranks=[0,1]；原生变体也使用相同组 |
| 39.matmul_range | 行/列切分或局部激活 | 实际投影/注意力输入输出分片、局部消费者、全rank关闭证明 |
| external.row40_in_block | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| external.row40_cross_block | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| 41.tail_column | KV head 切分型 | 各rank cache布局、head、页生命周期和所有rank恢复证明 |
| 20.operator_input_precision_transform.bits4 | 视觉张量 | 当前资格TP2；视觉模块是否复制需现场组与切分证据，不能由名称推断 |
| 20.operator_input_precision_transform.bits2 | 视觉张量 | 当前资格TP2；视觉模块是否复制需现场组与切分证据，不能由名称推断 |
| 20.operator_input_precision_transform.to_fp16 | 视觉张量 | 当前资格TP2；视觉模块是否复制需现场组与切分证据，不能由名称推断 |

明确的实现级双 rank 约束：第38行两档共用 Collective38Site.install 的 world_size==2、ranks==[0,1] 守卫（原生档继承同一检查）。其余行的表项是必须审查的切分语义，不把“当前资格TP2”误写成每个算子都硬编码两个rank。第24行的采样临时张量不属于row2持久权重，已更正文档分类；无运行代码变化。

补充实现证据：15.alias_detach 的 attach 直接要求 tensor_parallel_size==2（product_binding.py，ALIAS15_TP2_ACCEPTANCE_ONLY）。共同的0.26请求观测器 parallel_assessment 也只审定TP1/TP2，TP4返回V026_ONLY_TP1_TP2_REVIEWED。B.2保留这些执行边界，只把不适用项在启动时列出；不把“模型能启动”当成TP4故障可用。冻结套件当前要求特定TP2测试项，B.2若后续交付TP4启动探查，还需单独整合空可用清单的宿主展示；今晚的套件不修改。
