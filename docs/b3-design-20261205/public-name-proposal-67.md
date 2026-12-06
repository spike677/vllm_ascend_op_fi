# 已批准的 B.3 公开名称

67条内部配方/能力对应65个公开名；视觉16/20/32同位同变换合并为vision.compute_precision。第14行使用int4/fp8_coarse。

| 编号 | 内部名 | 公开名 | 库行 | B.2旧名 |
|---|---|---|---|---|
| F01 | b3.row2.weight_requant | weight.requant_bias | 2 | external.row2_faulty_requant |
| F02 | b3.row2.weight_bit_corruption | weight.sign_corruption | 2 | external.row2_param_perturb |
| F03 | b3.row3.activation_precision | activation.swiglu_precision | 3 | 3.act_fn_output_mantissa3_round |
| F04 | b3.row6.position_clip | rope.position_clip | 6 | external.row6_rope_clip4096 |
| F05 | b3.row7.projection_input_loss | projection.input_attenuation | 7 | external.module_input_gain |
| F06 | b3.row7.mlp_contribution_loss | mlp.contribution_loss | 7 | external.mlp_output_rows |
| F07 | b3.row9.quant_saturation | quant.saturation | 9 | external.quant_result_saturation |
| F08 | b3.row10.batch_scale_crowding | quant.batch_scale_crowding | 10 | quant.batch_shared_scale |
| F09 | b3.row10.scale_overestimate | quant.scale_overestimate | 10 | 10.qmm_pertoken_scale_gain |
| F10 | b3.row11.activation_requant | quant.activation_requant | 11 | 11.faulty_requant_half |
| F11 | b3.row12.vocabulary_collapse | lm_head.vocabulary_collapse | 12 | external.row12_lm_head_weight |
| F12 | b3.row14.key_integer_quant.token_post | kv.key_quant.int4.token_post | 14 | external.row14_int8_token_post |
| F13 | b3.row14.key_integer_quant.head_post | kv.key_quant.int4.head_post | 14 | external.row14_int8_head_post |
| F14 | b3.row14.key_floating_quant.token_post | kv.key_quant.fp8_coarse.token_post | 14 | external.row14_fp8_token_post |
| F15 | b3.row14.key_floating_quant.head_post | kv.key_quant.fp8_coarse.head_post | 14 | external.row14_fp8_head_post |
| F16 | b3.row14.key_integer_quant.token_pre | kv.key_quant.int4.token_pre | 14 | external.row14_int8_token_pre_saturating |
| F17 | b3.row14.key_integer_quant.head_pre | kv.key_quant.int4.head_pre | 14 | external.row14_int8_head_pre_saturating |
| F18 | b3.row14.key_floating_quant.token_pre | kv.key_quant.fp8_coarse.token_pre | 14 | external.row14_fp8_token_pre_saturating |
| F19 | b3.row14.key_floating_quant.head_pre | kv.key_quant.fp8_coarse.head_pre | 14 | external.row14_fp8_head_pre_saturating |
| F20 | b3.row15.alias_write_loss | attention.alias_write_loss | 15 | 15.alias_detach |
| F21 | b3.row16.visual_compute_precision | vision.compute_precision | 16 | external.conv3d_compute_downcast |
| F22 | b3.row17.spatial_padding | vision.spatial_padding | 17 | 17.spatial_padding |
| F23 | b3.row17.visual_output_gain | vision.output_gain | 17 | external.conv3d_output_gain |
| F24 | b3.row18.norm_output | norm.output_gain | 18 | 18.api_half |
| F25 | b3.row19.accumulation_precision | lm_head.accumulation_precision | 19 | external.row19_bf16_reverse_splitk |
| F26 | b3.row20.input_buffer_swap | projection.input_buffer_swap | 20 | 20.buffer_substitute |
| F27 | b3.row20.visual_operand_quant | vision.operand_quant | 20 | 20.operator_input_precision_transform, 20.operator_input_precision_transform.bits4, 20.operator_input_precision_transform.bits2 |
| F28 | b3.row21.weight_scale_corruption | weight.scale_corruption | 21 | external.row21_param_perturb |
| F29 | b3.row22.position_row_swap | rope.position_row_swap | 22 | 22.wrong_row |
| F30 | b3.row23.nonfinite_projection | projection.nonfinite | 23 | 39.output_proxy |
| F31 | b3.row24.sampling_noise_bias | sampling.noise_bias | 24 | external.row24_exponential_noise |
| F32 | b3.row26.attention_destination | attention.destination_misdirect | 26 | 26.fia_destination |
| F33 | b3.row28.attention_denominator_proxy | attention.denominator_proxy | 28 | 28.fia.query_partition_proxy |
| F34 | b3.row30.norm_variance_over | norm.variance_over | 30 | 18.variance_over4 |
| F35 | b3.row30.norm_variance_under | norm.variance_under | 30 | 18.variance_under4 |
| F36 | b3.row31.scale_transfer_corruption | quant.scale_transfer_corruption | 31 | 31.scale_transfer_break |
| F37 | b3.row31.requant_path | quant.requant_path | 31 | 31.dequant_requant_path |
| F38 | b3.row32.visual_input_quant | vision.input_quant | 32 | 32.conv3d_input_e4m3range_fakequant |
| F39 | b3.row32.visual_compute_precision | vision.compute_precision | 32 | external.conv3d_internal_recompute |
| F40 | b3.row37.rounding_bias | quant.rounding_bias | 37 | external.row37_rounding_trunc |
| F41 | b3.row38.communication_quant.entry | comm.allreduce_quant.entry | 38 | external.row38_entry_int8 |
| F42 | b3.row38.communication_quant.native | comm.allreduce_quant.native | 38 | external.row38_hccl_int8 |
| F43 | b3.row39.accumulation_range | matmul.accumulation_range | 39 | 39.matmul_range |
| F44 | b3.row40.kv_misdirect.in_block | kv.misdirect.in_block | 40 | external.row40_in_block |
| F45 | b3.row40.kv_misdirect.cross_block | kv.misdirect.cross_block | 40 | external.row40_cross_block |
| F46 | b3.row41.kv_tail_corruption | kv.tail_corruption | 41 | 41.tail_column |
| F47 | b3.row20.visual_operand_cast | vision.compute_precision | 20 | 20.operator_input_precision_transform.to_fp16 |
| F48 | generic.weight.bitflip_sign | weight.bitflip_sign | 通用 |  |
| F49 | generic.weight.zero | weight.zero | 通用 |  |
| F50 | generic.weight.random | weight.random | 通用 |  |
| F51 | generic.weight.precision | weight.precision | 通用 |  |
| F52 | generic.activation.bitflip_sign | activation.bitflip_sign | 通用 |  |
| F53 | generic.activation.bitflip_exponent | activation.bitflip_exponent | 通用 |  |
| F54 | generic.activation.zero | activation.zero | 通用 |  |
| F55 | generic.activation.nan | activation.nan | 通用 |  |
| F56 | generic.activation.inf | activation.inf | 通用 |  |
| F57 | generic.activation.random | activation.random | 通用 |  |
| F58 | generic.activation.precision | activation.precision | 通用 |  |
| F59 | generic.kv.bitflip_sign | kv.bitflip_sign | 通用 |  |
| F60 | generic.kv.bitflip_exponent | kv.bitflip_exponent | 通用 |  |
| F61 | generic.kv.zero | kv.zero | 通用 |  |
| F62 | generic.kv.nan | kv.nan | 通用 |  |
| F63 | generic.kv.random | kv.random | 通用 |  |
| F64 | generic.kv.precision | kv.precision | 通用 |  |
| F65 | generic.logits.nan | logits.nan | 通用 |  |
| F66 | generic.logits.inf | logits.inf | 通用 |  |
| F67 | generic.logits.random | logits.random | 通用 |  |
