# V2-Lite 49项普查到开发验证

组合：蓝区A2、0.26、CANN 9.1.0、DeepSeek-V2-Lite-W8A8、TP2、EP关闭。每项一次开发单循环，不登记资格。

18/22仅top-5 logprob变化，文本与token保持相同；39op文本/token变为“!!!!”。三项OFF/health和区域字节恢复通过，资源归零。不能描述为三项最终回答均异常。

| 机制 | Qwen技术模板对照 | V2当前结果 |
|---|---|---|
| external.row2_faulty_requant | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row2_param_perturb | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 3.act_fn_output_mantissa3_round | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row6_rope_clip4096 | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.module_input_gain | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.mlp_output_rows | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.quant_result_saturation | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| quant.batch_shared_scale | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 10.qmm_pertoken_scale_gain | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 11.faulty_requant_half | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row12_lm_head_weight | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row14_int8_token_post | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row14_int8_head_post | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row14_fp8_token_post | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row14_fp8_head_post | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row14_int8_token_pre_saturating | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row14_int8_head_pre_saturating | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row14_fp8_token_pre_saturating | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row14_fp8_head_pre_saturating | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 15.alias_detach | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.conv3d_compute_downcast | NOT_APPLICABLE_CURRENT_PROFILE | NOT_APPLICABLE_VISUAL_MODEL_ABSENT |
| 17.spatial_padding | NOT_APPLICABLE_CURRENT_PROFILE | NOT_APPLICABLE_VISUAL_MODEL_ABSENT |
| external.conv3d_output_gain | NOT_APPLICABLE_CURRENT_PROFILE | NOT_APPLICABLE_VISUAL_MODEL_ABSENT |
| 18.api_half | NEEDS_ADAPTATION | DEVELOPMENT_SINGLE_CYCLE_REVIEWED |
| external.row19_bf16_reverse_splitk | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 20.buffer_substitute | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 20.operator_input_precision_transform | NOT_APPLICABLE_CURRENT_PROFILE | NOT_APPLICABLE_VISUAL_MODEL_ABSENT |
| external.row21_param_perturb | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 22.wrong_row | NEEDS_ADAPTATION | DEVELOPMENT_SINGLE_CYCLE_REVIEWED |
| 39.output_proxy | NEEDS_ADAPTATION | DEVELOPMENT_SINGLE_CYCLE_REVIEWED |
| external.row24_exponential_noise | DIRECTLY_APPLICABLE | NEEDS_ADAPTATION_NOT_INJECTED |
| 26.fia_destination | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 28.fia.query_partition_proxy | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 18.variance_over4 | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 18.variance_under4 | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 31.scale_transfer_break | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 31.dequant_requant_path | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 32.conv3d_input_e4m3range_fakequant | NOT_APPLICABLE_CURRENT_PROFILE | NOT_APPLICABLE_VISUAL_MODEL_ABSENT |
| external.conv3d_internal_recompute | NOT_APPLICABLE_CURRENT_PROFILE | NOT_APPLICABLE_VISUAL_MODEL_ABSENT |
| external.row37_rounding_trunc | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row38_entry_int8 | DIRECTLY_APPLICABLE | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row38_hccl_int8 | DIRECTLY_APPLICABLE | NEEDS_ADAPTATION_NOT_INJECTED |
| 39.matmul_range | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row40_in_block | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| external.row40_cross_block | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 41.tail_column | NEEDS_ADAPTATION | NEEDS_ADAPTATION_NOT_INJECTED |
| 20.operator_input_precision_transform.bits4 | NOT_APPLICABLE_CURRENT_PROFILE | NOT_APPLICABLE_VISUAL_MODEL_ABSENT |
| 20.operator_input_precision_transform.bits2 | NOT_APPLICABLE_CURRENT_PROFILE | NOT_APPLICABLE_VISUAL_MODEL_ABSENT |
| 20.operator_input_precision_transform.to_fp16 | NOT_APPLICABLE_CURRENT_PROFILE | NOT_APPLICABLE_VISUAL_MODEL_ABSENT |

39op准备工具的162投影候选不是执行次数；每rank实测observed463、eligible/applied332。18每rank为220，22为108。精确计数、消费者及归档SHA见night-v2-single-cycle-review-20261204.json。

22序列化丢弃了consumer_calls和算子名称，但consumed=true由冻结MLA站点在校验真实Q→KV消费后写出；明确保留这一证据详细度限制。不存在新增原始命名调用证据。

9个视觉项因模型无视觉塔不适用当前模型。其余需要适配的项只列缺口，没有装许可试探。row24和row38两变体虽然静态函数匹配，但V2产品路由仍关闭。

服务结束时Python resource_tracker报告信号量/shared-memory清理告警；本窗口已退出且隔离撤销。这与已审计的产品leases/owners/bindings/wrappers为0分别记录，不能用后者抹去进程收尾告警。
