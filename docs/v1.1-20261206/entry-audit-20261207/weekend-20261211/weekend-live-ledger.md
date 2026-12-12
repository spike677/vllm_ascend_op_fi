# 独立诊断和前瞻逐项记录

每个组合按内部名合并第一次回执，跳过未执行的计划占位。改写和消费为两 rank 各站点的计数之和。没有站点记录时用横线表示。为避免混淆，改写前拒绝没有恢复结论。自动清理仅在独立复算基线、恢复请求并核对审计后记录。

## glm-026 诊断

| 预计 | 内部变体 | 结果 | 改写 | 消费 | 数值变化 | 读取者或未通过原因 | 恢复 |
|---|---|---|---:|---:|---|---|---|
| 不可开 | b3.row2.weight_requant | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | b3.row2.weight_bit_corruption | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | b3.row6.position_clip | 失败 | 0 | 0 | 未观察到 | B3_FUSED_ROPE_CALL_OR_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row9.quant_saturation | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row11.activation_requant | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row14.key_integer_quant.token_pre | 失败 | 0 | 0 | 未观察到 | B3_FUSED_ROPE_CALL_OR_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row14.key_floating_quant.head_pre | 失败 | 0 | 0 | 未观察到 | B3_FUSED_ROPE_CALL_OR_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row17.spatial_padding | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row20.input_buffer_swap | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row21.weight_scale_corruption | 改写前拒绝 | — | — | — | B3_WEIGHT_SCALE_TARGETS_INCOMPLETE | — |
| 不可开 | b3.row22.position_row_swap | 失败 | 0 | 0 | 未观察到 | B3_FUSED_ROPE_CALL_OR_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row26.attention_destination | 失败 | 0 | 0 | 未观察到 | B3_NATIVE_FIA_RESIDUAL_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row37.rounding_bias | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row39.accumulation_range | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | generic.weight.zero | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |

## glm-qwen4 诊断

| 预计 | 内部变体 | 结果 | 改写 | 消费 | 数值变化 | 读取者或未通过原因 | 恢复 |
|---|---|---|---:|---:|---|---|---|
| 不可开 | b3.row2.weight_requant | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | b3.row2.weight_bit_corruption | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | b3.row6.position_clip | 证据不全 | — | — | — | B3_RESULT_REQUEST_JOIN_UNPROVEN | 未证实，关停 |
| 不可开 | b3.row9.quant_saturation | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row11.activation_requant | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row14.key_integer_quant.token_pre | 改写前拒绝 | — | — | — | B3_KV_STRIDED_ROUTE_UNREVIEWED | — |
| 不可开 | b3.row14.key_floating_quant.head_pre | 改写前拒绝 | — | — | — | B3_KV_STRIDED_ROUTE_UNREVIEWED | — |
| 不可开 | b3.row17.spatial_padding | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row20.input_buffer_swap | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row21.weight_scale_corruption | 改写前拒绝 | — | — | — | B3_WEIGHT_SCALE_TARGETS_INCOMPLETE | — |
| 不可开 | b3.row22.position_row_swap | 未运行 | — | — | — | — | — |
| 不可开 | b3.row24.sampling_noise_bias | 改写前拒绝 | — | — | — | B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND | — |
| 不可开 | b3.row26.attention_destination | 证据不全 | — | — | — | B3_RESULT_REQUEST_JOIN_UNPROVEN | 未证实，关停 |
| 不可开 | b3.row37.rounding_bias | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row39.accumulation_range | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | generic.weight.zero | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |

## qwen2-026 前瞻

| 预计 | 内部变体 | 结果 | 改写 | 消费 | 数值变化 | 读取者或未通过原因 | 恢复 |
|---|---|---|---:|---:|---|---|---|
| 可开 | generic.activation.bitflip_exponent | 通过 | 896 | 896 | 有 | _C_ascend::npu_add_rms_norm_bias、vllm::unquantized_gemm | 原位重置 |
| 可开 | generic.activation.bitflip_sign | 通过 | 896 | 896 | 有 | _C_ascend::npu_add_rms_norm_bias、vllm::unquantized_gemm | 原位重置 |
| 可开 | generic.activation.inf | 通过 | 896 | 896 | 有 | _C_ascend::npu_add_rms_norm_bias、vllm::unquantized_gemm | 原位重置 |
| 可开 | generic.activation.nan | 失败 | 896 | 896 | 有 | _C_ascend::npu_add_rms_norm_bias、vllm::unquantized_gemm / P3_ROLE_NOT_FULLY_VALIDATED | 原位重置 |
| 可开 | generic.activation.precision | 通过 | 896 | 896 | 有 | _C_ascend::npu_add_rms_norm_bias、vllm::unquantized_gemm | 原位重置 |
| 可开 | generic.activation.random | 通过 | 896 | 896 | 有 | _C_ascend::npu_add_rms_norm_bias、vllm::unquantized_gemm | 原位重置 |
| 可开 | generic.activation.zero | 失败 | 896 | 896 | 有 | _C_ascend::npu_add_rms_norm_bias、vllm::unquantized_gemm / P3_ROLE_NOT_FULLY_VALIDATED | 原位重置 |
| 可开 | b3.row15.alias_write_loss | 通过 | 224 | 224 | 有 | vllm::unquantized_gemm | 原位重置 |
| 可开 | b3.row28.attention_denominator_proxy | 通过 | 56 | 56 | 有 | vllm::unquantized_gemm | 原位重置 |
| 可开 | b3.row38.communication_quant.entry | 通过 | 456 | 456 | 有 | 按消费边界核验 TP2 all_reduce entry | 原位重置 |
| 可开 | b3.row38.communication_quant.native | 通过 | 456 | 456 | 有 | 按消费边界核验 HCCL all_reduce | 原位重置 |
| 可开 | b3.row12.vocabulary_collapse | 通过 | 1 | 8 | 有 | 按消费边界核验 lm_head local vocabulary projection | 原位重置 |
| 可开 | b3.row19.accumulation_precision | 失败 | 8 | 0 | 有 | P3_ROLE_NOT_FULLY_VALIDATED | 原位重置 |
| 可开 | generic.logits.inf | 通过 | 8 | 8 | 有 | aten::softmax | 原位重置 |
| 可开 | generic.logits.nan | 通过 | 8 | 8 | 有 | aten::softmax | 原位重置 |
| 可开 | generic.logits.random | 通过 | 8 | 8 | 有 | aten::softmax | 原位重置 |
| 可开 | b3.row14.key_integer_quant.token_post | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | b3.row14.key_integer_quant.head_post | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | b3.row14.key_floating_quant.token_post | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | b3.row14.key_floating_quant.head_post | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | b3.row40.kv_misdirect.in_block | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | b3.row40.kv_misdirect.cross_block | 失败 | 0 | 168 | 未观察到 | 仅有读取计数，未改写 / M2_ZERO_HIT:model.layers.0.self_attn.attn | 自动清理、输出和审计已核 |
| 可开 | generic.kv.bitflip_exponent | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | generic.kv.bitflip_sign | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | generic.kv.nan | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | generic.kv.precision | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | generic.kv.random | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | generic.kv.zero | 通过 | 224 | 168 | 有 | 按消费边界核验 paged attention / KV lease ledger | 原位重置 |
| 可开 | b3.row23.nonfinite_projection | 通过 | 8 | 8 | 有 | _C_ascend::npu_add_rms_norm_bias | 原位重置 |
| 可开 | b3.row3.activation_precision | 通过 | 224 | 224 | 有 | vllm::unquantized_gemm | 原位重置 |
| 可开 | b3.row7.mlp_contribution_loss | 通过 | 224 | 224 | 有 | _C_ascend::npu_add_rms_norm_bias | 原位重置 |
| 可开 | b3.row41.kv_tail_corruption | 通过 | 168 | 168 | 有 | 按消费边界核验 FIA value cache | 原位重置 |
| 不可开 | b3.row2.weight_requant | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | b3.row2.weight_bit_corruption | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | b3.row6.position_clip | 改写前拒绝 | — | — | — | M2_COMPONENT_CLASS_ADAPTER_REQUIRED:attention.rope:vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding | — |
| 不可开 | b3.row7.projection_input_loss | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row9.quant_saturation | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row10.batch_scale_crowding | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row10.scale_overestimate | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row11.activation_requant | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row14.key_integer_quant.token_pre | 失败 | 0 | 168 | 未观察到 | 仅有读取计数，未改写 / B3_PRE_ROPE_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row14.key_integer_quant.head_pre | 失败 | 0 | 168 | 未观察到 | 仅有读取计数，未改写 / B3_PRE_ROPE_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row14.key_floating_quant.token_pre | 失败 | 0 | 168 | 未观察到 | 仅有读取计数，未改写 / B3_PRE_ROPE_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row14.key_floating_quant.head_pre | 失败 | 0 | 168 | 未观察到 | 仅有读取计数，未改写 / B3_PRE_ROPE_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row16.visual_compute_precision | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row17.spatial_padding | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row17.visual_output_gain | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row20.input_buffer_swap | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row20.visual_operand_quant | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row20.visual_operand_cast | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row21.weight_scale_corruption | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | b3.row22.position_row_swap | 改写前拒绝 | — | — | — | M2_COMPONENT_CLASS_ADAPTER_REQUIRED:attention.rope:vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding | — |
| 不可开 | b3.row26.attention_destination | 通过 | 224 | 224 | 有 | 按消费边界核验 FIA → residual AddRMSNorm operator family | 原位重置 |
| 不可开 | b3.row31.scale_transfer_corruption | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row31.requant_path | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row32.visual_input_quant | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row32.visual_compute_precision | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row37.rounding_bias | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row39.accumulation_range | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | generic.weight.bitflip_sign | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | generic.weight.precision | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | generic.weight.random | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 不可开 | generic.weight.zero | 改写前拒绝 | — | — | — | B3_WEIGHT_LAYOUT | — |
| 可开 | b3.row18.norm_output | 通过 | 448 | 448 | 有 | vllm::unquantized_gemm | 原位重置 |
| 可开 | b3.row30.norm_variance_over | 通过 | 448 | 448 | 有 | vllm::unquantized_gemm | 原位重置 |
| 可开 | b3.row30.norm_variance_under | 通过 | 448 | 448 | 有 | vllm::unquantized_gemm | 原位重置 |
| 可开 | b3.row24.sampling_noise_bias | 通过 | 8 | 8 | 有 | 按消费边界核验 runner.sampler noise operand | 原位重置 |

## v2lite-026 诊断

| 预计 | 内部变体 | 结果 | 改写 | 消费 | 数值变化 | 读取者或未通过原因 | 恢复 |
|---|---|---|---:|---:|---|---|---|
| 不可开 | b3.row6.position_clip | 失败 | 0 | 0 | 未观察到 | B3_FUSED_ROPE_CALL_OR_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row14.key_integer_quant.head_post | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row14.key_integer_quant.token_pre | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row14.key_floating_quant.head_pre | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row15.alias_write_loss | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row17.spatial_padding | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row20.input_buffer_swap | 改写前拒绝 | — | — | — | B3_NATIVE_INPUT_LOCAL_WIDTH_UNPROVEN | — |
| 不可开 | b3.row22.position_row_swap | 失败 | 0 | 0 | 未观察到 | B3_FUSED_ROPE_CALL_OR_WRITER_JOIN_UNPROVEN | 自动清理、输出和审计已核 |
| 不可开 | b3.row23.nonfinite_projection | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row26.attention_destination | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row28.attention_denominator_proxy | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row40.kv_misdirect.in_block | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row41.kv_tail_corruption | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | generic.kv.nan | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | generic.kv.zero | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |

## v2lite-qwen4 诊断

| 预计 | 内部变体 | 结果 | 改写 | 消费 | 数值变化 | 读取者或未通过原因 | 恢复 |
|---|---|---|---:|---:|---|---|---|
| 不可开 | b3.row6.position_clip | 证据不全 | — | — | — | B3_RESULT_REQUEST_JOIN_UNPROVEN | 未证实，关停 |
| 不可开 | b3.row14.key_integer_quant.head_post | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row14.key_integer_quant.token_pre | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row14.key_floating_quant.head_pre | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row15.alias_write_loss | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row17.spatial_padding | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row20.input_buffer_swap | 改写前拒绝 | — | — | — | B3_NATIVE_INPUT_LOCAL_WIDTH_UNPROVEN | — |
| 不可开 | b3.row22.position_row_swap | 证据不全 | — | — | — | B3_RESULT_REQUEST_JOIN_UNPROVEN | 未证实，关停 |
| 不可开 | b3.row23.nonfinite_projection | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_UNRESOLVED | — |
| 不可开 | b3.row24.sampling_noise_bias | 改写前拒绝 | — | — | — | B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND | — |
| 不可开 | b3.row26.attention_destination | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row28.attention_denominator_proxy | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row40.kv_misdirect.in_block | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | b3.row41.kv_tail_corruption | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | generic.kv.nan | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |
| 不可开 | generic.kv.zero | 改写前拒绝 | — | — | — | B3_SEMANTIC_ROLE_EMPTY | — |

