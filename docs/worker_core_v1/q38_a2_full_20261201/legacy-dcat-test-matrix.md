# 旧版 dcat 参考测试矩阵

实际执行蓝区 dcat-compat 和 registry；会话传输由 CPU 夹具提供。不是黄区 ELF 或 NPU 验收。

结果：PASSED，450/450。

|命令|会话|期望/实际 exit|输出要点|结果|
|---|---|---|---|---|
|`dcat "show external.row2_faulty_requant"`|NO_SESSION|0/0|external.row2_faulty_requant|PASS|
|`dcat "inject external.row2_faulty_requant"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row2_faulty_requant"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row2_faulty_requant"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row2_param_perturb"`|NO_SESSION|0/0|external.row2_param_perturb|PASS|
|`dcat "inject external.row2_param_perturb"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row2_param_perturb"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row2_param_perturb"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 3.act_fn_output_mantissa3_round"`|NO_SESSION|0/0|3.act_fn_output_mantissa3_round|PASS|
|`dcat "inject 3.act_fn_output_mantissa3_round"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 3.act_fn_output_mantissa3_round"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 3.act_fn_output_mantissa3_round"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row6_rope_clip4096"`|NO_SESSION|0/0|external.row6_rope_clip4096|PASS|
|`dcat "inject external.row6_rope_clip4096"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row6_rope_clip4096"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row6_rope_clip4096"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.module_input_gain"`|NO_SESSION|0/0|external.module_input_gain|PASS|
|`dcat "inject external.module_input_gain"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.module_input_gain"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.module_input_gain"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.mlp_output_rows"`|NO_SESSION|0/0|external.mlp_output_rows|PASS|
|`dcat "inject external.mlp_output_rows"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.mlp_output_rows"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.mlp_output_rows"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.quant_result_saturation"`|NO_SESSION|0/0|external.quant_result_saturation|PASS|
|`dcat "inject external.quant_result_saturation"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.quant_result_saturation"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.quant_result_saturation"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show quant.batch_shared_scale"`|NO_SESSION|0/0|quant.batch_shared_scale|PASS|
|`dcat "inject quant.batch_shared_scale"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query quant.batch_shared_scale"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean quant.batch_shared_scale"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 10.qmm_pertoken_scale_gain"`|NO_SESSION|0/0|10.qmm_pertoken_scale_gain|PASS|
|`dcat "inject 10.qmm_pertoken_scale_gain"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 10.qmm_pertoken_scale_gain"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 10.qmm_pertoken_scale_gain"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 11.faulty_requant_half"`|NO_SESSION|0/0|11.faulty_requant_half|PASS|
|`dcat "inject 11.faulty_requant_half"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 11.faulty_requant_half"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 11.faulty_requant_half"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row12_lm_head_weight"`|NO_SESSION|0/0|external.row12_lm_head_weight|PASS|
|`dcat "inject external.row12_lm_head_weight"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row12_lm_head_weight"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row12_lm_head_weight"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row14_int8_token_post"`|NO_SESSION|0/0|external.row14_int8_token_post|PASS|
|`dcat "inject external.row14_int8_token_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row14_int8_token_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row14_int8_token_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row14_int8_head_post"`|NO_SESSION|0/0|external.row14_int8_head_post|PASS|
|`dcat "inject external.row14_int8_head_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row14_int8_head_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row14_int8_head_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row14_fp8_token_post"`|NO_SESSION|0/0|external.row14_fp8_token_post|PASS|
|`dcat "inject external.row14_fp8_token_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row14_fp8_token_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row14_fp8_token_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row14_fp8_head_post"`|NO_SESSION|0/0|external.row14_fp8_head_post|PASS|
|`dcat "inject external.row14_fp8_head_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row14_fp8_head_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row14_fp8_head_post"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row14_int8_token_pre_saturating"`|NO_SESSION|0/0|external.row14_int8_token_pre_saturating|PASS|
|`dcat "inject external.row14_int8_token_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row14_int8_token_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row14_int8_token_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row14_int8_head_pre_saturating"`|NO_SESSION|0/0|external.row14_int8_head_pre_saturating|PASS|
|`dcat "inject external.row14_int8_head_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row14_int8_head_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row14_int8_head_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row14_fp8_token_pre_saturating"`|NO_SESSION|0/0|external.row14_fp8_token_pre_saturating|PASS|
|`dcat "inject external.row14_fp8_token_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row14_fp8_token_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row14_fp8_token_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row14_fp8_head_pre_saturating"`|NO_SESSION|0/0|external.row14_fp8_head_pre_saturating|PASS|
|`dcat "inject external.row14_fp8_head_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row14_fp8_head_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row14_fp8_head_pre_saturating"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 15.alias_detach"`|NO_SESSION|0/0|15.alias_detach|PASS|
|`dcat "inject 15.alias_detach"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 15.alias_detach"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 15.alias_detach"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.conv3d_compute_downcast"`|NO_SESSION|0/0|external.conv3d_compute_downcast|PASS|
|`dcat "inject external.conv3d_compute_downcast"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.conv3d_compute_downcast"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.conv3d_compute_downcast"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 17.spatial_padding"`|NO_SESSION|0/0|17.spatial_padding|PASS|
|`dcat "inject 17.spatial_padding"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 17.spatial_padding"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 17.spatial_padding"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.conv3d_output_gain"`|NO_SESSION|0/0|external.conv3d_output_gain|PASS|
|`dcat "inject external.conv3d_output_gain"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.conv3d_output_gain"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.conv3d_output_gain"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 18.api_half"`|NO_SESSION|0/0|18.api_half|PASS|
|`dcat "inject 18.api_half"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 18.api_half"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 18.api_half"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row19_bf16_reverse_splitk"`|NO_SESSION|0/0|external.row19_bf16_reverse_splitk|PASS|
|`dcat "inject external.row19_bf16_reverse_splitk"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row19_bf16_reverse_splitk"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row19_bf16_reverse_splitk"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 20.buffer_substitute"`|NO_SESSION|0/0|20.buffer_substitute|PASS|
|`dcat "inject 20.buffer_substitute"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 20.buffer_substitute"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 20.buffer_substitute"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 20.operator_input_precision_transform"`|NO_SESSION|0/0|20.operator_input_precision_transform|PASS|
|`dcat "inject 20.operator_input_precision_transform"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 20.operator_input_precision_transform"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 20.operator_input_precision_transform"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row21_param_perturb"`|NO_SESSION|0/0|external.row21_param_perturb|PASS|
|`dcat "inject external.row21_param_perturb"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row21_param_perturb"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row21_param_perturb"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 22.wrong_row"`|NO_SESSION|0/0|22.wrong_row|PASS|
|`dcat "inject 22.wrong_row"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 22.wrong_row"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 22.wrong_row"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 39.output_proxy"`|NO_SESSION|0/0|39.output_proxy|PASS|
|`dcat "inject 39.output_proxy"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 39.output_proxy"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 39.output_proxy"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row24_exponential_noise"`|NO_SESSION|0/0|external.row24_exponential_noise|PASS|
|`dcat "inject external.row24_exponential_noise"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row24_exponential_noise"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row24_exponential_noise"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 26.fia_destination"`|NO_SESSION|0/0|26.fia_destination|PASS|
|`dcat "inject 26.fia_destination"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 26.fia_destination"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 26.fia_destination"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 28.fia.query_partition_proxy"`|NO_SESSION|0/0|28.fia.query_partition_proxy|PASS|
|`dcat "inject 28.fia.query_partition_proxy"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 28.fia.query_partition_proxy"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 28.fia.query_partition_proxy"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 18.variance_over4"`|NO_SESSION|0/0|18.variance_over4|PASS|
|`dcat "inject 18.variance_over4"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 18.variance_over4"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 18.variance_over4"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 18.variance_under4"`|NO_SESSION|0/0|18.variance_under4|PASS|
|`dcat "inject 18.variance_under4"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 18.variance_under4"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 18.variance_under4"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 31.scale_transfer_break"`|NO_SESSION|0/0|31.scale_transfer_break|PASS|
|`dcat "inject 31.scale_transfer_break"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 31.scale_transfer_break"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 31.scale_transfer_break"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 31.dequant_requant_path"`|NO_SESSION|0/0|31.dequant_requant_path|PASS|
|`dcat "inject 31.dequant_requant_path"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 31.dequant_requant_path"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 31.dequant_requant_path"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 32.conv3d_input_e4m3range_fakequant"`|NO_SESSION|0/0|32.conv3d_input_e4m3range_fakequant|PASS|
|`dcat "inject 32.conv3d_input_e4m3range_fakequant"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 32.conv3d_input_e4m3range_fakequant"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 32.conv3d_input_e4m3range_fakequant"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.conv3d_internal_recompute"`|NO_SESSION|0/0|external.conv3d_internal_recompute|PASS|
|`dcat "inject external.conv3d_internal_recompute"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.conv3d_internal_recompute"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.conv3d_internal_recompute"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row37_rounding_trunc"`|NO_SESSION|0/0|external.row37_rounding_trunc|PASS|
|`dcat "inject external.row37_rounding_trunc"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row37_rounding_trunc"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row37_rounding_trunc"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row38_entry_int8"`|NO_SESSION|0/0|external.row38_entry_int8|PASS|
|`dcat "inject external.row38_entry_int8"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row38_entry_int8"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row38_entry_int8"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row38_hccl_int8"`|NO_SESSION|0/0|external.row38_hccl_int8|PASS|
|`dcat "inject external.row38_hccl_int8"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row38_hccl_int8"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row38_hccl_int8"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 39.matmul_range"`|NO_SESSION|0/0|39.matmul_range|PASS|
|`dcat "inject 39.matmul_range"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 39.matmul_range"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 39.matmul_range"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row40_in_block"`|NO_SESSION|0/0|external.row40_in_block|PASS|
|`dcat "inject external.row40_in_block"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row40_in_block"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row40_in_block"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show external.row40_cross_block"`|NO_SESSION|0/0|external.row40_cross_block|PASS|
|`dcat "inject external.row40_cross_block"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query external.row40_cross_block"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean external.row40_cross_block"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 41.tail_column"`|NO_SESSION|0/0|41.tail_column|PASS|
|`dcat "inject 41.tail_column"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 41.tail_column"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 41.tail_column"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 20.operator_input_precision_transform.bits4"`|NO_SESSION|0/0|20.operator_input_precision_transform.bits4|PASS|
|`dcat "inject 20.operator_input_precision_transform.bits4"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 20.operator_input_precision_transform.bits4"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 20.operator_input_precision_transform.bits4"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 20.operator_input_precision_transform.bits2"`|NO_SESSION|0/0|20.operator_input_precision_transform.bits2|PASS|
|`dcat "inject 20.operator_input_precision_transform.bits2"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 20.operator_input_precision_transform.bits2"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 20.operator_input_precision_transform.bits2"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show 20.operator_input_precision_transform.to_fp16"`|NO_SESSION|0/0|20.operator_input_precision_transform.to_fp16|PASS|
|`dcat "inject 20.operator_input_precision_transform.to_fp16"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "query 20.operator_input_precision_transform.to_fp16"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "clean 20.operator_input_precision_transform.to_fp16"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "list fault"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (all) values (true)"`|NO_SESSION|0/0|external.row2_faulty_requant|PASS|
|`dcat "list fault (class) values (A.perturb)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (A.precision)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (A.quant)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (C.comm)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (I.address)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (K.address)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (K.precision)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (K.storage)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (M.storage)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (O.accumulate)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (O.param)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (O.perturb)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (O.precision)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (R.perturb)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (W.perturb)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "list fault (class) values (W.quant)"`|NO_SESSION|0/0|会话=|PASS|
|`dcat "query fault"`|NO_SESSION|5/5|NO_PRODUCT_SESSION|PASS|
|`dcat "show unknown.mechanism"`|NO_SESSION|4/4|UNKNOWN|PASS|
|`dcat "show external.row2_faulty_requant extra"`|NO_SESSION|2/2|PARAMETERS_NOT_SUPPORTED_V1|PASS|
|`dcat "inject unknown.mechanism"`|NO_SESSION|4/4|UNKNOWN|PASS|
|`dcat "inject external.row2_faulty_requant extra"`|NO_SESSION|2/2|PARAMETERS_NOT_SUPPORTED_V1|PASS|
|`dcat "query unknown.mechanism"`|NO_SESSION|4/4|UNKNOWN|PASS|
|`dcat "query external.row2_faulty_requant extra"`|NO_SESSION|2/2|PARAMETERS_NOT_SUPPORTED_V1|PASS|
|`dcat "clean unknown.mechanism"`|NO_SESSION|4/4|UNKNOWN|PASS|
|`dcat "clean external.row2_faulty_requant extra"`|NO_SESSION|2/2|PARAMETERS_NOT_SUPPORTED_V1|PASS|
|`dcat "inject external.row2_faulty_requant"`|NO_SESSION|2/2|TEMPLATE_REQUIRED_VALUE_MISSING|PASS|
|`dcat "inject external.row2_faulty_requant"`|NO_SESSION|5/5|TEMPLATE_EXECUTABLE_REFUSED|PASS|
|`dcat "show external.row2_faulty_requant"`|CPU_SESSION_FIXTURE|0/0|external.row2_faulty_requant|PASS|
|`dcat "inject external.row2_faulty_requant"`|CPU_SESSION_FIXTURE|0/0|external.row2_faulty_requant|PASS|
|`dcat "query external.row2_faulty_requant"`|CPU_SESSION_FIXTURE|0/0|external.row2_faulty_requant|PASS|
|`dcat "clean external.row2_faulty_requant"`|CPU_SESSION_FIXTURE|0/0|external.row2_faulty_requant|PASS|
|`dcat "show external.row2_param_perturb"`|CPU_SESSION_FIXTURE|0/0|external.row2_param_perturb|PASS|
|`dcat "inject external.row2_param_perturb"`|CPU_SESSION_FIXTURE|0/0|external.row2_param_perturb|PASS|
|`dcat "query external.row2_param_perturb"`|CPU_SESSION_FIXTURE|0/0|external.row2_param_perturb|PASS|
|`dcat "clean external.row2_param_perturb"`|CPU_SESSION_FIXTURE|0/0|external.row2_param_perturb|PASS|
|`dcat "show 3.act_fn_output_mantissa3_round"`|CPU_SESSION_FIXTURE|0/0|3.act_fn_output_mantissa3_round|PASS|
|`dcat "inject 3.act_fn_output_mantissa3_round"`|CPU_SESSION_FIXTURE|0/0|3.act_fn_output_mantissa3_round|PASS|
|`dcat "query 3.act_fn_output_mantissa3_round"`|CPU_SESSION_FIXTURE|0/0|3.act_fn_output_mantissa3_round|PASS|
|`dcat "clean 3.act_fn_output_mantissa3_round"`|CPU_SESSION_FIXTURE|0/0|3.act_fn_output_mantissa3_round|PASS|
|`dcat "show external.row6_rope_clip4096"`|CPU_SESSION_FIXTURE|0/0|external.row6_rope_clip4096|PASS|
|`dcat "inject external.row6_rope_clip4096"`|CPU_SESSION_FIXTURE|0/0|external.row6_rope_clip4096|PASS|
|`dcat "query external.row6_rope_clip4096"`|CPU_SESSION_FIXTURE|0/0|external.row6_rope_clip4096|PASS|
|`dcat "clean external.row6_rope_clip4096"`|CPU_SESSION_FIXTURE|0/0|external.row6_rope_clip4096|PASS|
|`dcat "show external.module_input_gain"`|CPU_SESSION_FIXTURE|0/0|external.module_input_gain|PASS|
|`dcat "inject external.module_input_gain"`|CPU_SESSION_FIXTURE|0/0|external.module_input_gain|PASS|
|`dcat "query external.module_input_gain"`|CPU_SESSION_FIXTURE|0/0|external.module_input_gain|PASS|
|`dcat "clean external.module_input_gain"`|CPU_SESSION_FIXTURE|0/0|external.module_input_gain|PASS|
|`dcat "show external.mlp_output_rows"`|CPU_SESSION_FIXTURE|0/0|external.mlp_output_rows|PASS|
|`dcat "inject external.mlp_output_rows"`|CPU_SESSION_FIXTURE|0/0|external.mlp_output_rows|PASS|
|`dcat "query external.mlp_output_rows"`|CPU_SESSION_FIXTURE|0/0|external.mlp_output_rows|PASS|
|`dcat "clean external.mlp_output_rows"`|CPU_SESSION_FIXTURE|0/0|external.mlp_output_rows|PASS|
|`dcat "show external.quant_result_saturation"`|CPU_SESSION_FIXTURE|0/0|external.quant_result_saturation|PASS|
|`dcat "inject external.quant_result_saturation"`|CPU_SESSION_FIXTURE|0/0|external.quant_result_saturation|PASS|
|`dcat "query external.quant_result_saturation"`|CPU_SESSION_FIXTURE|0/0|external.quant_result_saturation|PASS|
|`dcat "clean external.quant_result_saturation"`|CPU_SESSION_FIXTURE|0/0|external.quant_result_saturation|PASS|
|`dcat "show quant.batch_shared_scale"`|CPU_SESSION_FIXTURE|0/0|quant.batch_shared_scale|PASS|
|`dcat "inject quant.batch_shared_scale"`|CPU_SESSION_FIXTURE|0/0|quant.batch_shared_scale|PASS|
|`dcat "query quant.batch_shared_scale"`|CPU_SESSION_FIXTURE|0/0|quant.batch_shared_scale|PASS|
|`dcat "clean quant.batch_shared_scale"`|CPU_SESSION_FIXTURE|0/0|quant.batch_shared_scale|PASS|
|`dcat "show 10.qmm_pertoken_scale_gain"`|CPU_SESSION_FIXTURE|0/0|10.qmm_pertoken_scale_gain|PASS|
|`dcat "inject 10.qmm_pertoken_scale_gain"`|CPU_SESSION_FIXTURE|0/0|10.qmm_pertoken_scale_gain|PASS|
|`dcat "query 10.qmm_pertoken_scale_gain"`|CPU_SESSION_FIXTURE|0/0|10.qmm_pertoken_scale_gain|PASS|
|`dcat "clean 10.qmm_pertoken_scale_gain"`|CPU_SESSION_FIXTURE|0/0|10.qmm_pertoken_scale_gain|PASS|
|`dcat "show 11.faulty_requant_half"`|CPU_SESSION_FIXTURE|0/0|11.faulty_requant_half|PASS|
|`dcat "inject 11.faulty_requant_half"`|CPU_SESSION_FIXTURE|0/0|11.faulty_requant_half|PASS|
|`dcat "query 11.faulty_requant_half"`|CPU_SESSION_FIXTURE|0/0|11.faulty_requant_half|PASS|
|`dcat "clean 11.faulty_requant_half"`|CPU_SESSION_FIXTURE|0/0|11.faulty_requant_half|PASS|
|`dcat "show external.row12_lm_head_weight"`|CPU_SESSION_FIXTURE|0/0|external.row12_lm_head_weight|PASS|
|`dcat "inject external.row12_lm_head_weight"`|CPU_SESSION_FIXTURE|0/0|external.row12_lm_head_weight|PASS|
|`dcat "query external.row12_lm_head_weight"`|CPU_SESSION_FIXTURE|0/0|external.row12_lm_head_weight|PASS|
|`dcat "clean external.row12_lm_head_weight"`|CPU_SESSION_FIXTURE|0/0|external.row12_lm_head_weight|PASS|
|`dcat "show external.row14_int8_token_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_token_post|PASS|
|`dcat "inject external.row14_int8_token_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_token_post|PASS|
|`dcat "query external.row14_int8_token_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_token_post|PASS|
|`dcat "clean external.row14_int8_token_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_token_post|PASS|
|`dcat "show external.row14_int8_head_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_head_post|PASS|
|`dcat "inject external.row14_int8_head_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_head_post|PASS|
|`dcat "query external.row14_int8_head_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_head_post|PASS|
|`dcat "clean external.row14_int8_head_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_head_post|PASS|
|`dcat "show external.row14_fp8_token_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_token_post|PASS|
|`dcat "inject external.row14_fp8_token_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_token_post|PASS|
|`dcat "query external.row14_fp8_token_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_token_post|PASS|
|`dcat "clean external.row14_fp8_token_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_token_post|PASS|
|`dcat "show external.row14_fp8_head_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_head_post|PASS|
|`dcat "inject external.row14_fp8_head_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_head_post|PASS|
|`dcat "query external.row14_fp8_head_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_head_post|PASS|
|`dcat "clean external.row14_fp8_head_post"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_head_post|PASS|
|`dcat "show external.row14_int8_token_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_token_pre_saturating|PASS|
|`dcat "inject external.row14_int8_token_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_token_pre_saturating|PASS|
|`dcat "query external.row14_int8_token_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_token_pre_saturating|PASS|
|`dcat "clean external.row14_int8_token_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_token_pre_saturating|PASS|
|`dcat "show external.row14_int8_head_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_head_pre_saturating|PASS|
|`dcat "inject external.row14_int8_head_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_head_pre_saturating|PASS|
|`dcat "query external.row14_int8_head_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_head_pre_saturating|PASS|
|`dcat "clean external.row14_int8_head_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_int8_head_pre_saturating|PASS|
|`dcat "show external.row14_fp8_token_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_token_pre_saturating|PASS|
|`dcat "inject external.row14_fp8_token_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_token_pre_saturating|PASS|
|`dcat "query external.row14_fp8_token_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_token_pre_saturating|PASS|
|`dcat "clean external.row14_fp8_token_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_token_pre_saturating|PASS|
|`dcat "show external.row14_fp8_head_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_head_pre_saturating|PASS|
|`dcat "inject external.row14_fp8_head_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_head_pre_saturating|PASS|
|`dcat "query external.row14_fp8_head_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_head_pre_saturating|PASS|
|`dcat "clean external.row14_fp8_head_pre_saturating"`|CPU_SESSION_FIXTURE|0/0|external.row14_fp8_head_pre_saturating|PASS|
|`dcat "show 15.alias_detach"`|CPU_SESSION_FIXTURE|0/0|15.alias_detach|PASS|
|`dcat "inject 15.alias_detach"`|CPU_SESSION_FIXTURE|0/0|15.alias_detach|PASS|
|`dcat "query 15.alias_detach"`|CPU_SESSION_FIXTURE|0/0|15.alias_detach|PASS|
|`dcat "clean 15.alias_detach"`|CPU_SESSION_FIXTURE|0/0|15.alias_detach|PASS|
|`dcat "show external.conv3d_compute_downcast"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_compute_downcast|PASS|
|`dcat "inject external.conv3d_compute_downcast"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_compute_downcast|PASS|
|`dcat "query external.conv3d_compute_downcast"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_compute_downcast|PASS|
|`dcat "clean external.conv3d_compute_downcast"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_compute_downcast|PASS|
|`dcat "show 17.spatial_padding"`|CPU_SESSION_FIXTURE|0/0|17.spatial_padding|PASS|
|`dcat "inject 17.spatial_padding"`|CPU_SESSION_FIXTURE|0/0|17.spatial_padding|PASS|
|`dcat "query 17.spatial_padding"`|CPU_SESSION_FIXTURE|0/0|17.spatial_padding|PASS|
|`dcat "clean 17.spatial_padding"`|CPU_SESSION_FIXTURE|0/0|17.spatial_padding|PASS|
|`dcat "show external.conv3d_output_gain"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_output_gain|PASS|
|`dcat "inject external.conv3d_output_gain"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_output_gain|PASS|
|`dcat "query external.conv3d_output_gain"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_output_gain|PASS|
|`dcat "clean external.conv3d_output_gain"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_output_gain|PASS|
|`dcat "show 18.api_half"`|CPU_SESSION_FIXTURE|0/0|18.api_half|PASS|
|`dcat "inject 18.api_half"`|CPU_SESSION_FIXTURE|0/0|18.api_half|PASS|
|`dcat "query 18.api_half"`|CPU_SESSION_FIXTURE|0/0|18.api_half|PASS|
|`dcat "clean 18.api_half"`|CPU_SESSION_FIXTURE|0/0|18.api_half|PASS|
|`dcat "show external.row19_bf16_reverse_splitk"`|CPU_SESSION_FIXTURE|0/0|external.row19_bf16_reverse_splitk|PASS|
|`dcat "inject external.row19_bf16_reverse_splitk"`|CPU_SESSION_FIXTURE|0/0|external.row19_bf16_reverse_splitk|PASS|
|`dcat "query external.row19_bf16_reverse_splitk"`|CPU_SESSION_FIXTURE|0/0|external.row19_bf16_reverse_splitk|PASS|
|`dcat "clean external.row19_bf16_reverse_splitk"`|CPU_SESSION_FIXTURE|0/0|external.row19_bf16_reverse_splitk|PASS|
|`dcat "show 20.buffer_substitute"`|CPU_SESSION_FIXTURE|0/0|20.buffer_substitute|PASS|
|`dcat "inject 20.buffer_substitute"`|CPU_SESSION_FIXTURE|0/0|20.buffer_substitute|PASS|
|`dcat "query 20.buffer_substitute"`|CPU_SESSION_FIXTURE|0/0|20.buffer_substitute|PASS|
|`dcat "clean 20.buffer_substitute"`|CPU_SESSION_FIXTURE|0/0|20.buffer_substitute|PASS|
|`dcat "show 20.operator_input_precision_transform"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform|PASS|
|`dcat "inject 20.operator_input_precision_transform"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform|PASS|
|`dcat "query 20.operator_input_precision_transform"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform|PASS|
|`dcat "clean 20.operator_input_precision_transform"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform|PASS|
|`dcat "show external.row21_param_perturb"`|CPU_SESSION_FIXTURE|0/0|external.row21_param_perturb|PASS|
|`dcat "inject external.row21_param_perturb"`|CPU_SESSION_FIXTURE|0/0|external.row21_param_perturb|PASS|
|`dcat "query external.row21_param_perturb"`|CPU_SESSION_FIXTURE|0/0|external.row21_param_perturb|PASS|
|`dcat "clean external.row21_param_perturb"`|CPU_SESSION_FIXTURE|0/0|external.row21_param_perturb|PASS|
|`dcat "show 22.wrong_row"`|CPU_SESSION_FIXTURE|0/0|22.wrong_row|PASS|
|`dcat "inject 22.wrong_row"`|CPU_SESSION_FIXTURE|0/0|22.wrong_row|PASS|
|`dcat "query 22.wrong_row"`|CPU_SESSION_FIXTURE|0/0|22.wrong_row|PASS|
|`dcat "clean 22.wrong_row"`|CPU_SESSION_FIXTURE|0/0|22.wrong_row|PASS|
|`dcat "show 39.output_proxy"`|CPU_SESSION_FIXTURE|0/0|39.output_proxy|PASS|
|`dcat "inject 39.output_proxy"`|CPU_SESSION_FIXTURE|0/0|39.output_proxy|PASS|
|`dcat "query 39.output_proxy"`|CPU_SESSION_FIXTURE|0/0|39.output_proxy|PASS|
|`dcat "clean 39.output_proxy"`|CPU_SESSION_FIXTURE|0/0|39.output_proxy|PASS|
|`dcat "show external.row24_exponential_noise"`|CPU_SESSION_FIXTURE|0/0|external.row24_exponential_noise|PASS|
|`dcat "inject external.row24_exponential_noise"`|CPU_SESSION_FIXTURE|0/0|external.row24_exponential_noise|PASS|
|`dcat "query external.row24_exponential_noise"`|CPU_SESSION_FIXTURE|0/0|external.row24_exponential_noise|PASS|
|`dcat "clean external.row24_exponential_noise"`|CPU_SESSION_FIXTURE|0/0|external.row24_exponential_noise|PASS|
|`dcat "show 26.fia_destination"`|CPU_SESSION_FIXTURE|0/0|26.fia_destination|PASS|
|`dcat "inject 26.fia_destination"`|CPU_SESSION_FIXTURE|0/0|26.fia_destination|PASS|
|`dcat "query 26.fia_destination"`|CPU_SESSION_FIXTURE|0/0|26.fia_destination|PASS|
|`dcat "clean 26.fia_destination"`|CPU_SESSION_FIXTURE|0/0|26.fia_destination|PASS|
|`dcat "show 28.fia.query_partition_proxy"`|CPU_SESSION_FIXTURE|0/0|28.fia.query_partition_proxy|PASS|
|`dcat "inject 28.fia.query_partition_proxy"`|CPU_SESSION_FIXTURE|0/0|28.fia.query_partition_proxy|PASS|
|`dcat "query 28.fia.query_partition_proxy"`|CPU_SESSION_FIXTURE|0/0|28.fia.query_partition_proxy|PASS|
|`dcat "clean 28.fia.query_partition_proxy"`|CPU_SESSION_FIXTURE|0/0|28.fia.query_partition_proxy|PASS|
|`dcat "show 18.variance_over4"`|CPU_SESSION_FIXTURE|0/0|18.variance_over4|PASS|
|`dcat "inject 18.variance_over4"`|CPU_SESSION_FIXTURE|0/0|18.variance_over4|PASS|
|`dcat "query 18.variance_over4"`|CPU_SESSION_FIXTURE|0/0|18.variance_over4|PASS|
|`dcat "clean 18.variance_over4"`|CPU_SESSION_FIXTURE|0/0|18.variance_over4|PASS|
|`dcat "show 18.variance_under4"`|CPU_SESSION_FIXTURE|0/0|18.variance_under4|PASS|
|`dcat "inject 18.variance_under4"`|CPU_SESSION_FIXTURE|0/0|18.variance_under4|PASS|
|`dcat "query 18.variance_under4"`|CPU_SESSION_FIXTURE|0/0|18.variance_under4|PASS|
|`dcat "clean 18.variance_under4"`|CPU_SESSION_FIXTURE|0/0|18.variance_under4|PASS|
|`dcat "show 31.scale_transfer_break"`|CPU_SESSION_FIXTURE|0/0|31.scale_transfer_break|PASS|
|`dcat "inject 31.scale_transfer_break"`|CPU_SESSION_FIXTURE|0/0|31.scale_transfer_break|PASS|
|`dcat "query 31.scale_transfer_break"`|CPU_SESSION_FIXTURE|0/0|31.scale_transfer_break|PASS|
|`dcat "clean 31.scale_transfer_break"`|CPU_SESSION_FIXTURE|0/0|31.scale_transfer_break|PASS|
|`dcat "show 31.dequant_requant_path"`|CPU_SESSION_FIXTURE|0/0|31.dequant_requant_path|PASS|
|`dcat "inject 31.dequant_requant_path"`|CPU_SESSION_FIXTURE|0/0|31.dequant_requant_path|PASS|
|`dcat "query 31.dequant_requant_path"`|CPU_SESSION_FIXTURE|0/0|31.dequant_requant_path|PASS|
|`dcat "clean 31.dequant_requant_path"`|CPU_SESSION_FIXTURE|0/0|31.dequant_requant_path|PASS|
|`dcat "show 32.conv3d_input_e4m3range_fakequant"`|CPU_SESSION_FIXTURE|0/0|32.conv3d_input_e4m3range_fakequant|PASS|
|`dcat "inject 32.conv3d_input_e4m3range_fakequant"`|CPU_SESSION_FIXTURE|0/0|32.conv3d_input_e4m3range_fakequant|PASS|
|`dcat "query 32.conv3d_input_e4m3range_fakequant"`|CPU_SESSION_FIXTURE|0/0|32.conv3d_input_e4m3range_fakequant|PASS|
|`dcat "clean 32.conv3d_input_e4m3range_fakequant"`|CPU_SESSION_FIXTURE|0/0|32.conv3d_input_e4m3range_fakequant|PASS|
|`dcat "show external.conv3d_internal_recompute"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_internal_recompute|PASS|
|`dcat "inject external.conv3d_internal_recompute"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_internal_recompute|PASS|
|`dcat "query external.conv3d_internal_recompute"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_internal_recompute|PASS|
|`dcat "clean external.conv3d_internal_recompute"`|CPU_SESSION_FIXTURE|0/0|external.conv3d_internal_recompute|PASS|
|`dcat "show external.row37_rounding_trunc"`|CPU_SESSION_FIXTURE|0/0|external.row37_rounding_trunc|PASS|
|`dcat "inject external.row37_rounding_trunc"`|CPU_SESSION_FIXTURE|0/0|external.row37_rounding_trunc|PASS|
|`dcat "query external.row37_rounding_trunc"`|CPU_SESSION_FIXTURE|0/0|external.row37_rounding_trunc|PASS|
|`dcat "clean external.row37_rounding_trunc"`|CPU_SESSION_FIXTURE|0/0|external.row37_rounding_trunc|PASS|
|`dcat "show external.row38_entry_int8"`|CPU_SESSION_FIXTURE|0/0|external.row38_entry_int8|PASS|
|`dcat "inject external.row38_entry_int8"`|CPU_SESSION_FIXTURE|0/0|external.row38_entry_int8|PASS|
|`dcat "query external.row38_entry_int8"`|CPU_SESSION_FIXTURE|0/0|external.row38_entry_int8|PASS|
|`dcat "clean external.row38_entry_int8"`|CPU_SESSION_FIXTURE|0/0|external.row38_entry_int8|PASS|
|`dcat "show external.row38_hccl_int8"`|CPU_SESSION_FIXTURE|0/0|external.row38_hccl_int8|PASS|
|`dcat "inject external.row38_hccl_int8"`|CPU_SESSION_FIXTURE|0/0|external.row38_hccl_int8|PASS|
|`dcat "query external.row38_hccl_int8"`|CPU_SESSION_FIXTURE|0/0|external.row38_hccl_int8|PASS|
|`dcat "clean external.row38_hccl_int8"`|CPU_SESSION_FIXTURE|0/0|external.row38_hccl_int8|PASS|
|`dcat "show 39.matmul_range"`|CPU_SESSION_FIXTURE|0/0|39.matmul_range|PASS|
|`dcat "inject 39.matmul_range"`|CPU_SESSION_FIXTURE|0/0|39.matmul_range|PASS|
|`dcat "query 39.matmul_range"`|CPU_SESSION_FIXTURE|0/0|39.matmul_range|PASS|
|`dcat "clean 39.matmul_range"`|CPU_SESSION_FIXTURE|0/0|39.matmul_range|PASS|
|`dcat "show external.row40_in_block"`|CPU_SESSION_FIXTURE|0/0|external.row40_in_block|PASS|
|`dcat "inject external.row40_in_block"`|CPU_SESSION_FIXTURE|0/0|external.row40_in_block|PASS|
|`dcat "query external.row40_in_block"`|CPU_SESSION_FIXTURE|0/0|external.row40_in_block|PASS|
|`dcat "clean external.row40_in_block"`|CPU_SESSION_FIXTURE|0/0|external.row40_in_block|PASS|
|`dcat "show external.row40_cross_block"`|CPU_SESSION_FIXTURE|0/0|external.row40_cross_block|PASS|
|`dcat "inject external.row40_cross_block"`|CPU_SESSION_FIXTURE|0/0|external.row40_cross_block|PASS|
|`dcat "query external.row40_cross_block"`|CPU_SESSION_FIXTURE|0/0|external.row40_cross_block|PASS|
|`dcat "clean external.row40_cross_block"`|CPU_SESSION_FIXTURE|0/0|external.row40_cross_block|PASS|
|`dcat "show 41.tail_column"`|CPU_SESSION_FIXTURE|0/0|41.tail_column|PASS|
|`dcat "inject 41.tail_column"`|CPU_SESSION_FIXTURE|0/0|41.tail_column|PASS|
|`dcat "query 41.tail_column"`|CPU_SESSION_FIXTURE|0/0|41.tail_column|PASS|
|`dcat "clean 41.tail_column"`|CPU_SESSION_FIXTURE|0/0|41.tail_column|PASS|
|`dcat "show 20.operator_input_precision_transform.bits4"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.bits4|PASS|
|`dcat "inject 20.operator_input_precision_transform.bits4"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.bits4|PASS|
|`dcat "query 20.operator_input_precision_transform.bits4"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.bits4|PASS|
|`dcat "clean 20.operator_input_precision_transform.bits4"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.bits4|PASS|
|`dcat "show 20.operator_input_precision_transform.bits2"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.bits2|PASS|
|`dcat "inject 20.operator_input_precision_transform.bits2"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.bits2|PASS|
|`dcat "query 20.operator_input_precision_transform.bits2"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.bits2|PASS|
|`dcat "clean 20.operator_input_precision_transform.bits2"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.bits2|PASS|
|`dcat "show 20.operator_input_precision_transform.to_fp16"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.to_fp16|PASS|
|`dcat "inject 20.operator_input_precision_transform.to_fp16"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.to_fp16|PASS|
|`dcat "query 20.operator_input_precision_transform.to_fp16"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.to_fp16|PASS|
|`dcat "clean 20.operator_input_precision_transform.to_fp16"`|CPU_SESSION_FIXTURE|0/0|20.operator_input_precision_transform.to_fp16|PASS|
|`dcat "list fault"`|CPU_SESSION_FIXTURE|0/0|会话=|PASS|
|`dcat "list fault (all) values (true)"`|CPU_SESSION_FIXTURE|0/0|external.row2_faulty_requant|PASS|
|`dcat "list fault (class) values (A.perturb)"`|CPU_SESSION_FIXTURE|0/0|A.perturb|PASS|
|`dcat "list fault (class) values (A.precision)"`|CPU_SESSION_FIXTURE|0/0|A.precision|PASS|
|`dcat "list fault (class) values (A.quant)"`|CPU_SESSION_FIXTURE|0/0|A.quant|PASS|
|`dcat "list fault (class) values (C.comm)"`|CPU_SESSION_FIXTURE|0/0|C.comm|PASS|
|`dcat "list fault (class) values (I.address)"`|CPU_SESSION_FIXTURE|0/0|I.address|PASS|
|`dcat "list fault (class) values (K.address)"`|CPU_SESSION_FIXTURE|0/0|K.address|PASS|
|`dcat "list fault (class) values (K.precision)"`|CPU_SESSION_FIXTURE|0/0|K.precision|PASS|
|`dcat "list fault (class) values (K.storage)"`|CPU_SESSION_FIXTURE|0/0|K.storage|PASS|
|`dcat "list fault (class) values (M.storage)"`|CPU_SESSION_FIXTURE|0/0|M.storage|PASS|
|`dcat "list fault (class) values (O.accumulate)"`|CPU_SESSION_FIXTURE|0/0|O.accumulate|PASS|
|`dcat "list fault (class) values (O.param)"`|CPU_SESSION_FIXTURE|0/0|O.param|PASS|
|`dcat "list fault (class) values (O.perturb)"`|CPU_SESSION_FIXTURE|0/0|O.perturb|PASS|
|`dcat "list fault (class) values (O.precision)"`|CPU_SESSION_FIXTURE|0/0|O.precision|PASS|
|`dcat "list fault (class) values (R.perturb)"`|CPU_SESSION_FIXTURE|0/0|R.perturb|PASS|
|`dcat "list fault (class) values (W.perturb)"`|CPU_SESSION_FIXTURE|0/0|W.perturb|PASS|
|`dcat "list fault (class) values (W.quant)"`|CPU_SESSION_FIXTURE|0/0|W.quant|PASS|
|`dcat "query fault"`|CPU_SESSION_FIXTURE|0/0|CPU_SESSION_FIXTURE_NO_NPU|PASS|
|`dcat "show unknown.mechanism"`|CPU_SESSION_FIXTURE|4/4|UNKNOWN|PASS|
|`dcat "show external.row2_faulty_requant extra"`|CPU_SESSION_FIXTURE|2/2|PARAMETERS_NOT_SUPPORTED_V1|PASS|
|`dcat "inject unknown.mechanism"`|CPU_SESSION_FIXTURE|4/4|UNKNOWN|PASS|
|`dcat "inject external.row2_faulty_requant extra"`|CPU_SESSION_FIXTURE|2/2|PARAMETERS_NOT_SUPPORTED_V1|PASS|
|`dcat "query unknown.mechanism"`|CPU_SESSION_FIXTURE|4/4|UNKNOWN|PASS|
|`dcat "query external.row2_faulty_requant extra"`|CPU_SESSION_FIXTURE|2/2|PARAMETERS_NOT_SUPPORTED_V1|PASS|
|`dcat "clean unknown.mechanism"`|CPU_SESSION_FIXTURE|4/4|UNKNOWN|PASS|
|`dcat "clean external.row2_faulty_requant extra"`|CPU_SESSION_FIXTURE|2/2|PARAMETERS_NOT_SUPPORTED_V1|PASS|
|`dcat "inject external.row2_faulty_requant"`|CPU_SESSION_FIXTURE|2/2|TEMPLATE_REQUIRED_VALUE_MISSING|PASS|
|`dcat "inject external.row2_faulty_requant"`|CPU_SESSION_FIXTURE|5/5|TEMPLATE_EXECUTABLE_REFUSED|PASS|
