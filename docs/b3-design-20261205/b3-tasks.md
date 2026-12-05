# B.3 逐项任务表

更新：2026-12-06T00:07:47+08:00。当前窗口：`无`。
下一步：完整67项接线/CPU门禁；文本代表项下一窗口；不自动冻结。

47项库配方、20项通用能力、9项框架任务。状态直接来自 pilot-state.json；开发试点通过不等于最终身份登记。
今晚不自动冻结、不打标签、不切LATEST。截图需要正式入口和演示资料就绪；当前 screenshot_ready 逐项记录。

| 编号 | 新名 / B.2旧名 | 组 | 截图需要 | 状态 / 实现范围 | 实测结果 | 阻塞原因 | 证据 |
|---|---|---|---|---|---|---|---|
| F01 | b3.row2.weight_requant<br>external.row2_faulty_requant | 文本 | 是 | 代表项实测通过；试点开发身份，非正式产品/登记 | 短回答异常；八请求恢复逐位一致；审计零；inject=1.860；clean=0.738；故障token/s=2.264 | — | [first-window-review.json](first-window-review.json)<br>[range-comparison.json](range-comparison.json)<br>[pilot-originals.json](pilot-originals.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json) |
| F02 | b3.row2.weight_bit_corruption<br>external.row2_param_perturb | 文本 | 是 | 未开始； | 未取得 | — | — |
| F03 | b3.row3.activation_precision<br>3.act_fn_output_mantissa3_round | 文本 | 是 | 代表项实测通过；r8试点开发身份；正式产品/资格尚未完成 | 16条中出现短回答变化；16条恢复逐位一致；审计零；inject=0.157；clean=0.155；基线token/s=2.984；故障token/s=2.100 | — | [second-window-review.json](second-window-review.json)<br>[short-answer-search-review.json](short-answer-search-review.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json) |
| F04 | b3.row6.position_clip<br>external.row6_rope_clip4096 | 8K | 是 | 未开始； | 未取得 | — | — |
| F05 | b3.row7.projection_input_loss<br>external.module_input_gain | 文本 | 是 | 未开始； | 未取得 | — | — |
| F06 | b3.row7.mlp_contribution_loss<br>external.mlp_output_rows | 文本 | 是 | 未开始； | 未取得 | — | — |
| F07 | b3.row9.quant_saturation<br>external.quant_result_saturation | 文本 | 是 | 未开始； | 未取得 | — | — |
| F08 | b3.row10.batch_scale_crowding<br>quant.batch_shared_scale | B8 | 是 | 未开始； | 未取得 | — | — |
| F09 | b3.row10.scale_overestimate<br>10.qmm_pertoken_scale_gain | 文本 | 是 | 未开始； | 未取得 | — | — |
| F10 | b3.row11.activation_requant<br>11.faulty_requant_half | 文本 | 是 | 未开始； | 未取得 | — | — |
| F11 | b3.row12.vocabulary_collapse<br>external.row12_lm_head_weight | 文本 | 是 | 未开始； | 未取得 | — | — |
| F12 | b3.row14.key_integer_quant.token_post<br>external.row14_int8_token_post | 文本 | 是 | 代表项实测通过；r8试点开发身份；正式产品/资格尚未完成 | 16条中出现短回答变化；16条恢复逐位一致；审计零；两rank各16层真实KV读取/释放前字节恢复；inject=0.342；clean=0.502；基线token/s=3.628；故障token/s=2.028 | — | [second-window-review.json](second-window-review.json)<br>[short-answer-search-review.json](short-answer-search-review.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json) |
| F13 | b3.row14.key_integer_quant.head_post<br>external.row14_int8_head_post | 文本 | 是 | 未开始； | 未取得 | — | — |
| F14 | b3.row14.key_floating_quant.token_post<br>external.row14_fp8_token_post | 文本 | 是 | 未开始； | 未取得 | — | — |
| F15 | b3.row14.key_floating_quant.head_post<br>external.row14_fp8_head_post | 文本 | 是 | 未开始； | 未取得 | — | — |
| F16 | b3.row14.key_integer_quant.token_pre<br>external.row14_int8_token_pre_saturating | 文本 | 是 | 未开始； | 未取得 | — | — |
| F17 | b3.row14.key_integer_quant.head_pre<br>external.row14_int8_head_pre_saturating | 文本 | 是 | 未开始； | 未取得 | — | — |
| F18 | b3.row14.key_floating_quant.token_pre<br>external.row14_fp8_token_pre_saturating | 文本 | 是 | 未开始； | 未取得 | — | — |
| F19 | b3.row14.key_floating_quant.head_pre<br>external.row14_fp8_head_pre_saturating | 文本 | 是 | 未开始； | 未取得 | — | — |
| F20 | b3.row15.alias_write_loss<br>15.alias_detach | 文本 | 是 | 未开始； | 未取得 | — | — |
| F21 | b3.row16.visual_compute_precision<br>external.conv3d_compute_downcast | 视觉 | 是 | 未开始； | 未取得 | — | — |
| F22 | b3.row17.spatial_padding<br>17.spatial_padding | 视觉 | 是 | 未开始； | 未取得 | — | — |
| F23 | b3.row17.visual_output_gain<br>external.conv3d_output_gain | 视觉 | 是 | 未开始； | 未取得 | — | — |
| F24 | b3.row18.norm_output<br>18.api_half | 文本 | 是 | 代表项实测通过；试点开发身份，非正式产品/登记 | 短回答异常；八请求恢复逐位一致；审计零；inject=0.063；clean=0.058；故障token/s=2.090 | — | [first-window-review.json](first-window-review.json)<br>[range-comparison.json](range-comparison.json)<br>[pilot-originals.json](pilot-originals.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json) |
| F25 | b3.row19.accumulation_precision<br>external.row19_bf16_reverse_splitk | 文本 | 是 | 未开始； | 未取得 | — | — |
| F26 | b3.row20.input_buffer_swap<br>20.buffer_substitute | 文本 | 是 | 未开始； | 未取得 | — | — |
| F27 | b3.row20.visual_operand_quant<br>20.operator_input_precision_transform<br>20.operator_input_precision_transform.bits4<br>20.operator_input_precision_transform.bits2 | 视觉 | 是 | 未开始； | 未取得 | — | — |
| F28 | b3.row21.weight_scale_corruption<br>external.row21_param_perturb | 文本 | 是 | 未开始； | 未取得 | — | — |
| F29 | b3.row22.position_row_swap<br>22.wrong_row | 文本 | 是 | 未开始； | 未取得 | — | — |
| F30 | b3.row23.nonfinite_projection<br>39.output_proxy | 文本 | 是 | 代表项实测通过；r8试点开发身份；正式产品/资格尚未完成 | 8条非有限结构化回包；服务存活；恢复逐位一致；审计零；inject=0.048；clean=0.046；基线token/s=3.313 | — | [second-window-review.json](second-window-review.json)<br>[short-answer-search-review.json](short-answer-search-review.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json) |
| F31 | b3.row24.sampling_noise_bias<br>external.row24_exponential_noise | 文本 | 是 | 未开始； | 未取得 | — | — |
| F32 | b3.row26.attention_destination<br>26.fia_destination | 文本 | 是 | 未开始； | 未取得 | — | — |
| F33 | b3.row28.attention_denominator_proxy<br>28.fia.query_partition_proxy | 文本 | 是 | 未开始； | 未取得 | — | — |
| F34 | b3.row30.norm_variance_over<br>18.variance_over4 | 文本 | 是 | 未开始； | 未取得 | — | — |
| F35 | b3.row30.norm_variance_under<br>18.variance_under4 | 文本 | 是 | 未开始； | 未取得 | — | — |
| F36 | b3.row31.scale_transfer_corruption<br>31.scale_transfer_break | 文本 | 是 | 未开始； | 未取得 | — | — |
| F37 | b3.row31.requant_path<br>31.dequant_requant_path | 文本 | 是 | 未开始； | 未取得 | — | — |
| F38 | b3.row32.visual_input_quant<br>32.conv3d_input_e4m3range_fakequant | 视觉 | 是 | 未开始； | 未取得 | — | — |
| F39 | b3.row32.visual_compute_precision<br>external.conv3d_internal_recompute | 视觉 | 是 | 未开始； | 未取得 | — | — |
| F40 | b3.row37.rounding_bias<br>external.row37_rounding_trunc | 文本 | 是 | 未开始； | 未取得 | — | — |
| F41 | b3.row38.communication_quant.entry<br>external.row38_entry_int8 | 通信 | 是 | 未开始； | 未取得 | — | — |
| F42 | b3.row38.communication_quant.native<br>external.row38_hccl_int8 | 通信 | 是 | 未开始； | 未取得 | — | — |
| F43 | b3.row39.accumulation_range<br>39.matmul_range | 文本 | 是 | 未开始； | 未取得 | — | — |
| F44 | b3.row40.kv_misdirect.in_block<br>external.row40_in_block | 文本 | 是 | 未开始； | 未取得 | — | — |
| F45 | b3.row40.kv_misdirect.cross_block<br>external.row40_cross_block | 文本 | 是 | 未开始； | 未取得 | — | — |
| F46 | b3.row41.kv_tail_corruption<br>41.tail_column | 文本 | 是 | 未开始； | 未取得 | — | — |
| F47 | b3.row20.visual_operand_cast<br>20.operator_input_precision_transform.to_fp16 | 视觉 | 是 | 未开始； | 未取得 | — | — |
| F48 | generic.weight.bitflip_sign<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F49 | generic.weight.zero<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F50 | generic.weight.random<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F51 | generic.weight.precision<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F52 | generic.activation.bitflip_sign<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F53 | generic.activation.bitflip_exponent<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F54 | generic.activation.zero<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F55 | generic.activation.nan<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F56 | generic.activation.inf<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F57 | generic.activation.random<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F58 | generic.activation.precision<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F59 | generic.kv.bitflip_sign<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F60 | generic.kv.bitflip_exponent<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F61 | generic.kv.zero<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F62 | generic.kv.nan<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F63 | generic.kv.random<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F64 | generic.kv.precision<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F65 | generic.logits.nan<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F66 | generic.logits.inf<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| F67 | generic.logits.random<br>— | 文本 | 未指定 | 已实现；数学原语；完整产品路由待接入 | 未取得 | — | [generic.py](../../fault_injection/b3/generic.py)<br>[test_generic.py](../../experiments/b3_full_20261205/test_generic.py)<br>[full-cpu-progress.json](full-cpu-progress.json) |
| P01 | 位置表<br>— | 框架 | 否 | CPU 通过；五项试点一次语义扫描；67项完整角色表待补 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P02 | 分发点<br>— | 框架 | 否 | CPU 通过；试点预装193个瞬态、48个KV分发点；全量待补 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P03 | 批量配置<br>— | 框架 | 否 | 代表项实测通过；单RPC配置6个试点配方；67项未测 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P04 | 能力缓存<br>— | 框架 | 否 | CPU 通过；试点缓存与身份变化拒绝通过；完整CLI待补 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P05 | 两种模式<br>— | 框架 | 否 | 已实现；日常试点；正式验收证据模式待接入 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P06 | 非有限值结构化返回<br>— | 框架 | 否 | CPU 通过；逐rank归因/有效JSON已实现；23实机进行中 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P07 | TP通用<br>— | 框架 | 否 | 已实现；N-rank身份/准入策略和四rank CPU通过；Worker接线待完成 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| P08 | 并发<br>— | 框架 | 否 | 未开始；当前试点串行；B8与多请求跳过待补 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P09 | 卡死处理<br>— | 框架 | 否 | 已实现；服务器断点执行；诊断/暂停策略CPU通过，完整监控执行器待接入 | 未取得 | — | [b3-plan.md](b3-plan.md) |

晨报按 screenshot_ready、实测状态及 blocked_reason 汇总“可以截图 / 还不能截 / 阻塞”，不从计划倒推已完成。
