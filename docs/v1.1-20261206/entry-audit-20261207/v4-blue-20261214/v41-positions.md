# v41 · TP2 / EP2 · dummy 小样

逐项核对两个 rank。写入/读取按 rank 列出。第 12 行非词表归属 rank 应为 0/0。关闭项列出实机拒绝点。dummy 不评价推理效果。

| 机制 | 角色 | 预测 | 适配成本 | 验证程度 | 入口 | 写入/读取或拒绝点 | 恢复 |
|---|---|---|---|---|---|---|---|
| b3.row10.batch_scale_crowding | decoder.dynamic_quant_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | BATCH_SHARED_REQUIRES_MULTIPLE_SEQUENCES | — |
| b3.row10.scale_overestimate | decoder.dynamic_quant_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row11.activation_requant | decoder.dynamic_quant_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row12.vocabulary_collapse | decoder.lm_head | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=0/0 | 是 |
| b3.row14.key_floating_quant.head_post | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row14.key_floating_quant.head_pre | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row14.key_floating_quant.token_post | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row14.key_floating_quant.token_pre | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row14.key_integer_quant.head_post | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row14.key_integer_quant.head_pre | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row14.key_integer_quant.token_post | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row14.key_integer_quant.token_pre | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row15.alias_write_loss | attention.full_attention_backend | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row16.visual_compute_precision | vision.patch_conv3d | VIOLATED | 确实不适用 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row17.spatial_padding | vision.patch_conv3d | VIOLATED | 确实不适用 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row17.visual_output_gain | vision.patch_conv3d | VIOLATED | 确实不适用 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row18.norm_output | decoder.input_and_post_attention_norm | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| b3.row19.accumulation_precision | decoder.lm_head | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| b3.row2.weight_bit_corruption | attention.output_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row2.weight_requant | attention.output_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row20.input_buffer_swap | decoder.native_residual_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row20.visual_operand_cast | vision.patch_conv3d | VIOLATED | 确实不适用 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row20.visual_operand_quant | vision.patch_conv3d | VIOLATED | 确实不适用 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row21.weight_scale_corruption | attention.output_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row22.position_row_swap | attention.rope | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row23.nonfinite_projection | decoder.final_mlp_output_projection.last_valid_token | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row24.sampling_noise_bias | sampler.exponential_noise | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row26.attention_destination | attention.full_attention_backend | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row28.attention_denominator_proxy | attention.full_attention_backend | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row3.activation_precision | decoder.swiglu_output | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row30.norm_variance_over | decoder.input_and_post_attention_norm | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| b3.row30.norm_variance_under | decoder.input_and_post_attention_norm | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| b3.row31.requant_path | decoder.dynamic_quant_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row31.scale_transfer_corruption | decoder.dynamic_quant_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row32.visual_compute_precision | vision.patch_conv3d | VIOLATED | 确实不适用 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row32.visual_input_quant | vision.patch_conv3d | VIOLATED | 确实不适用 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row37.rounding_bias | decoder.dynamic_quant_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row38.communication_quant.entry | tp.collective_buffers | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=32/32 · 1=32/32 | 是 |
| b3.row38.communication_quant.native | tp.collective_buffers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_HCCL_LIBRARY_SHA_REQUIRED | — |
| b3.row39.accumulation_range | decoder.local_column_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row40.kv_misdirect.cross_block | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row40.kv_misdirect.in_block | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row41.kv_tail_corruption | attention.new_key_all_layers | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | B3_KV_PAGE_BARRIER_REQUIRED | — |
| b3.row6.position_clip | attention.rope | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row7.mlp_contribution_loss | decoder.mlp_output | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| b3.row7.projection_input_loss | decoder.dynamic_quant_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| b3.row9.quant_saturation | decoder.dynamic_quant_projection | VIOLATED | 需新增适配 | 未确认 | 开发试验扩展 | M2_SOFTWARE_STACK_ADAPTER_REQUIRED | — |
| generic.activation.bitflip_exponent | decoder.generic_activation | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.activation.bitflip_sign | decoder.generic_activation | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.activation.inf | decoder.generic_activation | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.activation.nan | decoder.generic_activation | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.activation.precision | decoder.generic_activation | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.activation.random | decoder.generic_activation | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.activation.zero | decoder.generic_activation | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.kv.bitflip_exponent | attention.new_key_all_layers | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |
| generic.kv.bitflip_sign | attention.new_key_all_layers | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |
| generic.kv.nan | attention.new_key_all_layers | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |
| generic.kv.precision | attention.new_key_all_layers | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |
| generic.kv.random | attention.new_key_all_layers | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |
| generic.kv.zero | attention.new_key_all_layers | UNKNOWN | 只改映射 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |
| generic.logits.inf | decoder.logits | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.logits.nan | decoder.logits | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.logits.random | decoder.logits | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=4/4 · 1=4/4 | 是 |
| generic.weight.bitflip_sign | attention.output_projection | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |
| generic.weight.precision | attention.output_projection | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |
| generic.weight.random | attention.output_projection | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |
| generic.weight.zero | attention.output_projection | SATISFIED | 直接复用 | 小样实测 | 开发试验扩展 | 0=1/1 · 1=1/1 | 是 |

## 分层抽查

覆盖 40 项，12 个角色。全部在写入前拒绝，两 rank 清理审计通过，末次推理与基线一致。没有证实误拒，未能绕过部署前置条件独立评价的项不计误拒率。

- cost 需新增适配 33，只改映射 12，确实不适用 7，直接复用 15
- verification 未确认 40，小样实测 27
- entry 开发试验扩展 67

## 现场关闭原因

- BATCH_SHARED_REQUIRES_MULTIPLE_SEQUENCES 1
- M2_SOFTWARE_STACK_ADAPTER_REQUIRED 27
- B3_KV_PAGE_BARRIER_REQUIRED 11
- B3_HCCL_LIBRARY_SHA_REQUIRED 1
