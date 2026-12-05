# B.3 发布说明附表：B.2旧名 → B.3新名

本表供黄区重新合入CFE，49条旧名映射到47个新名。当前只是待发布版本的迁移说明，不是已发布产品目录。

用户仍使用 `dcat "show/inject/query/clean <名称>"`，但名称改为右列；不能称命令完全不变。B.2旧资格不授予B.3新配方，旧版CFE和证据先备份保留，不做静默别名。

合入时：锁定最终B.3 wheel/配方/登记SHA → 备份现有CFE并记SHA → 按右列去重生成47个新section → 检查新名/参数冲突 → list/show逐项核对 → 用正式入口执行五项试点/后续验收。未经发布不把此表直接切到运行服务。

| 库行 | B.2旧名 | B.3新名 |
|---|---|---|
| 2 | `external.row2_faulty_requant` | `b3.row2.weight_requant` |
| 2 | `external.row2_param_perturb` | `b3.row2.weight_bit_corruption` |
| 3 | `3.act_fn_output_mantissa3_round` | `b3.row3.activation_precision` |
| 6 | `external.row6_rope_clip4096` | `b3.row6.position_clip` |
| 7 | `external.module_input_gain` | `b3.row7.projection_input_loss` |
| 7 | `external.mlp_output_rows` | `b3.row7.mlp_contribution_loss` |
| 9 | `external.quant_result_saturation` | `b3.row9.quant_saturation` |
| 10 | `quant.batch_shared_scale` | `b3.row10.batch_scale_crowding` |
| 10 | `10.qmm_pertoken_scale_gain` | `b3.row10.scale_overestimate` |
| 11 | `11.faulty_requant_half` | `b3.row11.activation_requant` |
| 12 | `external.row12_lm_head_weight` | `b3.row12.vocabulary_collapse` |
| 14 | `external.row14_int8_token_post` | `b3.row14.key_integer_quant.token_post` |
| 14 | `external.row14_int8_head_post` | `b3.row14.key_integer_quant.head_post` |
| 14 | `external.row14_fp8_token_post` | `b3.row14.key_floating_quant.token_post` |
| 14 | `external.row14_fp8_head_post` | `b3.row14.key_floating_quant.head_post` |
| 14 | `external.row14_int8_token_pre_saturating` | `b3.row14.key_integer_quant.token_pre` |
| 14 | `external.row14_int8_head_pre_saturating` | `b3.row14.key_integer_quant.head_pre` |
| 14 | `external.row14_fp8_token_pre_saturating` | `b3.row14.key_floating_quant.token_pre` |
| 14 | `external.row14_fp8_head_pre_saturating` | `b3.row14.key_floating_quant.head_pre` |
| 15/27 | `15.alias_detach` | `b3.row15.alias_write_loss` |
| 16 | `external.conv3d_compute_downcast` | `b3.row16.visual_compute_precision` |
| 17 | `17.spatial_padding` | `b3.row17.spatial_padding` |
| 17 | `external.conv3d_output_gain` | `b3.row17.visual_output_gain` |
| 18 | `18.api_half` | `b3.row18.norm_output` |
| 19 | `external.row19_bf16_reverse_splitk` | `b3.row19.accumulation_precision` |
| 20 | `20.buffer_substitute` | `b3.row20.input_buffer_swap` |
| 20 | `20.operator_input_precision_transform` | `b3.row20.visual_operand_quant` |
| 21 | `external.row21_param_perturb` | `b3.row21.weight_scale_corruption` |
| 22 | `22.wrong_row` | `b3.row22.position_row_swap` |
| 23 | `39.output_proxy` | `b3.row23.nonfinite_projection` |
| 24 | `external.row24_exponential_noise` | `b3.row24.sampling_noise_bias` |
| 26 | `26.fia_destination` | `b3.row26.attention_destination` |
| 28/35 | `28.fia.query_partition_proxy` | `b3.row28.attention_denominator_proxy` |
| 30 | `18.variance_over4` | `b3.row30.norm_variance_over` |
| 30 | `18.variance_under4` | `b3.row30.norm_variance_under` |
| 31 | `31.scale_transfer_break` | `b3.row31.scale_transfer_corruption` |
| 31 | `31.dequant_requant_path` | `b3.row31.requant_path` |
| 32 | `32.conv3d_input_e4m3range_fakequant` | `b3.row32.visual_input_quant` |
| 32 | `external.conv3d_internal_recompute` | `b3.row32.visual_compute_precision` |
| 37 | `external.row37_rounding_trunc` | `b3.row37.rounding_bias` |
| 38 | `external.row38_entry_int8` | `b3.row38.communication_quant.entry` |
| 38 | `external.row38_hccl_int8` | `b3.row38.communication_quant.native` |
| 39 | `39.matmul_range` | `b3.row39.accumulation_range` |
| 40 | `external.row40_in_block` | `b3.row40.kv_misdirect.in_block` |
| 40 | `external.row40_cross_block` | `b3.row40.kv_misdirect.cross_block` |
| 41 | `41.tail_column` | `b3.row41.kv_tail_corruption` |
| 20 | `20.operator_input_precision_transform.bits4` | `b3.row20.visual_operand_quant` |
| 20 | `20.operator_input_precision_transform.bits2` | `b3.row20.visual_operand_quant` |
| 20 | `20.operator_input_precision_transform.to_fp16` | `b3.row20.visual_operand_cast` |

库行20的 `20.operator_input_precision_transform`、`.bits4`、`.bits2` 共用 `b3.row20.visual_operand_quant`，只生成一个新section；`.to_fp16`仍是独立cast配方。

第17行幅值代理新名为 `b3.row17.visual_output_gain`，不再使用前稿未发布的 `visual_output_loss`。截图/报告注明实际版本和固定配方，不能把旧图标成B.3结果。
