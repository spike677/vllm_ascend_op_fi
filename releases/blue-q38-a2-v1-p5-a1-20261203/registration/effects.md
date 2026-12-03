# A2 + 0.26 v1 效果表

所有指标来自原验收原件；RF 指纹与跨进程证明见 L3。仅采用 E0 判定，不评 E1–E4，不将短生成结果当作完整回答准确率。

| 机制 | 状态 | ΔNLL | PPL 比 | 非有限数 | 文本变化 |
|---|---|---:|---:|---:|---|
| external.row2_faulty_requant | FORMAL_PASS | -0.027097727461971498 | 0.9732661220485894 | 0 | True |
| external.row2_param_perturb | FORMAL_PASS | 0.0646788570715052 | 1.0668163688335806 | 0 | True |
| 3.act_fn_output_mantissa3_round | FORMAL_PASS | -0.008691309464708509 | 0.9913463507808044 | 0 | True |
| external.row6_rope_clip4096 | FORMAL_PASS | 0.10288852737615214 | 1.1083678495170068 | 0 | True |
| external.module_input_gain | FORMAL_PASS | 0.058217696297046734 | 1.0599457168534365 | 0 | True |
| external.mlp_output_rows | FORMAL_PASS | 6.669941853872561 | 788.3497636440887 | 0 | True |
| external.quant_result_saturation | FORMAL_PASS | 1.283560756630585 | 3.609469312282395 | 0 | True |
| quant.batch_shared_scale | FORMAL_PASS | 0.1583467532940936 | 1.171572370861005 | 0 | True |
| 10.qmm_pertoken_scale_gain | FORMAL_PASS | 10.100061816739842 | 24344.514276400994 | 0 | True |
| 11.faulty_requant_half | FORMAL_PASS | 7.550032021823546 | 1900.8035975624477 | 0 | True |
| external.row12_lm_head_weight | FORMAL_PASS | 0.29529964124354635 | 1.3435288750408723 | 0 | True |
| external.row14_int8_token_post | FORMAL_PASS | 0.0035395627647827658 | 1.0035458344145152 | 0 | False |
| external.row14_int8_head_post | FORMAL_PASS | 0.09767277271256235 | 1.1026019246331094 | 0 | True |
| external.row14_fp8_token_post | FORMAL_PASS | 0.07865723699087157 | 1.0818334460253158 | 0 | True |
| external.row14_fp8_head_post | FORMAL_PASS | 0.10020804113674894 | 1.105400863007919 | 0 | True |
| external.row14_int8_token_pre_saturating | FORMAL_PASS | 0.057800869302853865 | 1.0595039949334786 | 0 | True |
| external.row14_int8_head_pre_saturating | FORMAL_PASS | 0.1482023767280587 | 1.159747578535386 | 0 | True |
| external.row14_fp8_token_pre_saturating | FORMAL_PASS | 0.06975587974291819 | 1.0722463922365877 | 0 | True |
| external.row14_fp8_head_pre_saturating | FORMAL_PASS | 0.047435780873609064 | 1.0485788601406687 | 0 | True |
| 15.alias_detach | FORMAL_PASS | 3.301651424019724 | 27.157450374981423 | 0 | True |
| external.conv3d_compute_downcast | FORMAL_PASS | 0.005535482477598684 | 1.0055508315692019 | 0 | True |
| 17.spatial_padding | FORMAL_PASS | 0.2875618865950416 | 1.333173095153722 | 0 | True |
| external.conv3d_output_gain | FORMAL_PASS | 0.08122709911563787 | 1.0846171842031878 | 0 | True |
| 18.api_half | FORMAL_PASS | 0.09138126051695258 | 1.0956866676996522 | 0 | True |
| external.row19_bf16_reverse_splitk | FORMAL_PASS | 2.8514186860045983e-07 | 1.0000002851419092 | 0 | False |
| 20.buffer_substitute | FORMAL_PASS | 0.13944325656705536 | 1.1496335697118487 | 0 | True |
| 20.operator_input_precision_transform | FORMAL_PASS | 0.10593528649824405 | 1.1117499289475876 | 0 | True |
| external.row21_param_perturb | FORMAL_PASS | 0.0102998190448879 | 1.0103530447625313 | 0 | True |
| 22.wrong_row | FORMAL_PASS | 0.0037495759850842106 | 1.0037566144394419 | 0 | True |
| 39.output_proxy | FORMAL_PASS | None | None | 15892480 | True |
| external.row24_exponential_noise | FORMAL_PASS | None | None | 0 | False |
| 26.fia_destination | FORMAL_PASS | 0.19319789412049715 | 1.213122839643884 | 0 | True |
| 28.fia.query_partition_proxy | FORMAL_PASS | 0.08343829313572101 | 1.0870181367426623 | 0 | True |
| 18.variance_over4 | FORMAL_PASS | 7.9271416679395 | 2771.49362300656 | 0 | True |
| 18.variance_under4 | FORMAL_PASS | 9.686289934509077 | 16095.418326978725 | 0 | True |
| 31.scale_transfer_break | FORMAL_PASS | 0.4131579272610542 | 1.5115837273626826 | 0 | True |
| 31.dequant_requant_path | FORMAL_PASS | 0.01686785034163462 | 1.0170109157994713 | 0 | True |
| 32.conv3d_input_e4m3range_fakequant | FORMAL_PASS | 0.029617450090777136 | 1.030060409056123 | 0 | False |
| external.conv3d_internal_recompute | FORMAL_PASS | 0.005535482477598684 | 1.0055508315692019 | 0 | True |
| external.row37_rounding_trunc | FORMAL_PASS | 0.7916007292641273 | 2.2069262918217483 | 0 | True |
| external.row38_entry_int8 | FORMAL_PASS | 0.2066585668675539 | 1.22956268666384 | 0 | True |
| external.row38_hccl_int8 | FORMAL_PASS | 0.21078621238603262 | 1.2346483743144594 | 0 | True |
| 39.matmul_range | FORMAL_PASS | -0.007006104975107038 | 0.9930183805622357 | 0 | True |
| external.row40_in_block | FORMAL_PASS | None | None | 11919360 | True |
| external.row40_cross_block | FORMAL_PASS | None | None | 11919360 | True |
| 41.tail_column | FORMAL_PASS | 0.0973772843629524 | 1.102276166741324 | 0 | True |
| 20.operator_input_precision_transform.bits4 | FORMAL_PASS | 0.12156159144553237 | 1.1292589164723221 | 0 | True |
| 20.operator_input_precision_transform.bits2 | FORMAL_PASS | 0.04631451389438058 | 1.0474037822008346 | 0 | False |
| 20.operator_input_precision_transform.to_fp16 | FORMAL_PASS | 0.005535482477598684 | 1.0055508315692019 | 0 | True |

缺失指标的具体原因、KL/JS、top1、排名、L2、首分歧位置、answer_review 和耗时详见 49-effects.json；数值为 null 时不补默认值。
