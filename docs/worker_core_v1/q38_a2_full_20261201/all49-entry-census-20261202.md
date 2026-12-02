# 重新冻结前49项真实入口检查

2026-12-02，A2 Qwen3.8 W8A8，0.26 / CANN 9.1 / TP2，卡2/5。五个profile各一个服务，无许可、无enable。49项全部通过，无其他产品缺口。所有窗口exit 0且隔离已撤销。

每项均检查两个rank的capabilities、真实dcat list/show、完整range及零租约/owner/binding/wrapper。CLI原始stdout/stderr按SHA复核；show中的实际会话range和登记range一致。此结果仅证明入口，不是注入验收、L3登记或最终资格。

T=文本1024/4/seq1；V=视觉1024/4/seq1/grid[1,4,4]；C=文本1024/16/seq1；B=文本1024/4/seq8；R=文本8192/4/seq1。全部single_chunk=true。

| 序号 | 机制 | Profile | capabilities | dcat list/show | 结果 |
|---|---|---|---|---|---|
| 1 | external.row2_faulty_requant | T | 两rank通过 | 通过 | 通过 |
| 2 | external.row14_int8_token_post | T | 两rank通过 | 通过 | 通过 |
| 3 | external.row40_in_block | T | 两rank通过 | 通过 | 通过 |
| 4 | external.row24_exponential_noise | T | 两rank通过 | 通过 | 通过 |
| 5 | external.row12_lm_head_weight | T | 两rank通过 | 通过 | 通过 |
| 6 | external.row2_param_perturb | T | 两rank通过 | 通过 | 通过 |
| 7 | 3.act_fn_output_mantissa3_round | T | 两rank通过 | 通过 | 通过 |
| 8 | external.module_input_gain | T | 两rank通过 | 通过 | 通过 |
| 9 | external.mlp_output_rows | T | 两rank通过 | 通过 | 通过 |
| 10 | external.quant_result_saturation | T | 两rank通过 | 通过 | 通过 |
| 11 | 10.qmm_pertoken_scale_gain | T | 两rank通过 | 通过 | 通过 |
| 12 | 11.faulty_requant_half | T | 两rank通过 | 通过 | 通过 |
| 13 | external.row14_int8_head_post | T | 两rank通过 | 通过 | 通过 |
| 14 | external.row14_fp8_token_post | T | 两rank通过 | 通过 | 通过 |
| 15 | external.row14_fp8_head_post | T | 两rank通过 | 通过 | 通过 |
| 16 | external.row14_int8_token_pre_saturating | T | 两rank通过 | 通过 | 通过 |
| 17 | external.row14_int8_head_pre_saturating | T | 两rank通过 | 通过 | 通过 |
| 18 | external.row14_fp8_token_pre_saturating | T | 两rank通过 | 通过 | 通过 |
| 19 | external.row14_fp8_head_pre_saturating | T | 两rank通过 | 通过 | 通过 |
| 20 | 15.alias_detach | T | 两rank通过 | 通过 | 通过 |
| 21 | 18.api_half | T | 两rank通过 | 通过 | 通过 |
| 22 | external.row19_bf16_reverse_splitk | T | 两rank通过 | 通过 | 通过 |
| 23 | 20.buffer_substitute | T | 两rank通过 | 通过 | 通过 |
| 24 | external.row21_param_perturb | T | 两rank通过 | 通过 | 通过 |
| 25 | 22.wrong_row | T | 两rank通过 | 通过 | 通过 |
| 26 | 39.output_proxy | T | 两rank通过 | 通过 | 通过 |
| 27 | 26.fia_destination | T | 两rank通过 | 通过 | 通过 |
| 28 | 28.fia.query_partition_proxy | T | 两rank通过 | 通过 | 通过 |
| 29 | 18.variance_over4 | T | 两rank通过 | 通过 | 通过 |
| 30 | 18.variance_under4 | T | 两rank通过 | 通过 | 通过 |
| 31 | 31.scale_transfer_break | T | 两rank通过 | 通过 | 通过 |
| 32 | 31.dequant_requant_path | T | 两rank通过 | 通过 | 通过 |
| 33 | external.row37_rounding_trunc | T | 两rank通过 | 通过 | 通过 |
| 34 | 39.matmul_range | T | 两rank通过 | 通过 | 通过 |
| 35 | external.row40_cross_block | T | 两rank通过 | 通过 | 通过 |
| 36 | 41.tail_column | T | 两rank通过 | 通过 | 通过 |
| 37 | external.conv3d_compute_downcast | V | 两rank通过 | 通过 | 通过 |
| 38 | 17.spatial_padding | V | 两rank通过 | 通过 | 通过 |
| 39 | external.conv3d_output_gain | V | 两rank通过 | 通过 | 通过 |
| 40 | 20.operator_input_precision_transform | V | 两rank通过 | 通过 | 通过 |
| 41 | 32.conv3d_input_e4m3range_fakequant | V | 两rank通过 | 通过 | 通过 |
| 42 | external.conv3d_internal_recompute | V | 两rank通过 | 通过 | 通过 |
| 43 | 20.operator_input_precision_transform.bits4 | V | 两rank通过 | 通过 | 通过 |
| 44 | 20.operator_input_precision_transform.bits2 | V | 两rank通过 | 通过 | 通过 |
| 45 | 20.operator_input_precision_transform.to_fp16 | V | 两rank通过 | 通过 | 通过 |
| 46 | quant.batch_shared_scale | B | 两rank通过 | 通过 | 通过 |
| 47 | external.row38_hccl_int8 | C | 两rank通过 | 通过 | 通过 |
| 48 | external.row38_entry_int8 | C | 两rank通过 | 通过 | 通过 |
| 49 | external.row6_rope_clip4096 | R | 两rank通过 | 通过 | 通过 |

逐项range、身份SHA、窗口、原件清单SHA：experiments/q38_a2_full_20261201/all49-entry-census-20261202.json。五个profile源码清单相同：bf183d31fcacf1828a1e0e035d5ad9f1475e87b95b0462457fe36ebcd4be9b5e。

产品改动仍仅获批的KV明确名单和LM-head词表守卫。重新冻结后49项全部重新注入验证；旧B8/8K及row2原件不计入新身份。
