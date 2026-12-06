# 冻结 c22 验收登记逐项表

更新时间：2026-12-06T20:28:39.431102+08:00。所有统计从 JSON 逐项状态汇总。
公开名 65，内部配方 67；C22_REVIEW_PASSED_SURVEY_ONLY 40；FAILED_UNREGISTERED 25。正式登记 0，c23 全部重新采集。

|公开名|内部配方|组|进度|原因/依据|
|---|---|---|---|---|
|weight.requant_bias|b3.row2.weight_requant|文本|C22_REVIEW_PASSED_SURVEY_ONLY|rc1-l3\first-two.json|
|weight.sign_corruption|b3.row2.weight_bit_corruption|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|activation.swiglu_precision|b3.row3.activation_precision|文本|C22_REVIEW_PASSED_SURVEY_ONLY|rc1-l3\a03.json|
|rope.position_clip|b3.row6.position_clip|8K|C22_REVIEW_PASSED_SURVEY_ONLY||
|projection.input_attenuation|b3.row7.projection_input_loss|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|mlp.contribution_loss|b3.row7.mlp_contribution_loss|文本|C22_REVIEW_PASSED_SURVEY_ONLY|rc1-l3\a03.json|
|quant.saturation|b3.row9.quant_saturation|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|quant.batch_scale_crowding|b3.row10.batch_scale_crowding|B8|FAILED_UNREGISTERED|ValueError: B3_BATCH_FRAME_IDENTITY_OR_FAILURE|
|quant.scale_overestimate|b3.row10.scale_overestimate|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|quant.activation_requant|b3.row11.activation_requant|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|lm_head.vocabulary_collapse|b3.row12.vocabulary_collapse|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|kv.key_quant.int4.token_post|b3.row14.key_integer_quant.token_post|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.key_quant.int4.head_post|b3.row14.key_integer_quant.head_post|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.key_quant.fp8_coarse.token_post|b3.row14.key_floating_quant.token_post|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.key_quant.fp8_coarse.head_post|b3.row14.key_floating_quant.head_post|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.key_quant.int4.token_pre|b3.row14.key_integer_quant.token_pre|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.key_quant.int4.head_pre|b3.row14.key_integer_quant.head_pre|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.key_quant.fp8_coarse.token_pre|b3.row14.key_floating_quant.token_pre|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.key_quant.fp8_coarse.head_pre|b3.row14.key_floating_quant.head_pre|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|attention.alias_write_loss|b3.row15.alias_write_loss|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|vision.compute_precision|b3.row16.visual_compute_precision<br>b3.row32.visual_compute_precision<br>b3.row20.visual_operand_cast|视觉|C22_REVIEW_PASSED_SURVEY_ONLY||
|vision.spatial_padding|b3.row17.spatial_padding|视觉|C22_REVIEW_PASSED_SURVEY_ONLY||
|vision.output_gain|b3.row17.visual_output_gain|视觉|C22_REVIEW_PASSED_SURVEY_ONLY||
|norm.output_gain|b3.row18.norm_output|文本|C22_REVIEW_PASSED_SURVEY_ONLY|rc1-l3\first-two.json|
|lm_head.accumulation_precision|b3.row19.accumulation_precision|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|projection.input_buffer_swap|b3.row20.input_buffer_swap|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|vision.operand_quant|b3.row20.visual_operand_quant|视觉|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|weight.scale_corruption|b3.row21.weight_scale_corruption|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|rope.position_row_swap|b3.row22.position_row_swap|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|projection.nonfinite|b3.row23.nonfinite_projection|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|sampling.noise_bias|b3.row24.sampling_noise_bias|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|attention.destination_misdirect|b3.row26.attention_destination|文本|FAILED_UNREGISTERED|B3_ACCEPTANCE_EVIDENCE_IMPLEMENTATION_PENDING; approved c23 acceptance-only repair after survey|
|attention.denominator_proxy|b3.row28.attention_denominator_proxy|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|norm.variance_over|b3.row30.norm_variance_over|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|norm.variance_under|b3.row30.norm_variance_under|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|quant.scale_transfer_corruption|b3.row31.scale_transfer_corruption|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|quant.requant_path|b3.row31.requant_path|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|vision.input_quant|b3.row32.visual_input_quant|视觉|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|quant.rounding_bias|b3.row37.rounding_bias|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|comm.allreduce_quant.entry|b3.row38.communication_quant.entry|通信|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|comm.allreduce_quant.native|b3.row38.communication_quant.native|通信|C22_REVIEW_PASSED_SURVEY_ONLY||
|matmul.accumulation_range|b3.row39.accumulation_range|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|kv.misdirect.in_block|b3.row40.kv_misdirect.in_block|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.misdirect.cross_block|b3.row40.kv_misdirect.cross_block|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_GROUP_NO_CHANGE|
|kv.tail_corruption|b3.row41.kv_tail_corruption|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|weight.bitflip_sign|generic.weight.bitflip_sign|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|weight.zero|generic.weight.zero|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|weight.random|generic.weight.random|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|weight.precision|generic.weight.precision|文本|FAILED_UNREGISTERED|RuntimeError: CLI_REJECTED:{"command": {"verb": "inject", "name": "weight.precision", "row": null}, "exit_code": 4, "ranks": [{"ok": false, "rank": 0, "code": "B3_TRACE_REFERENCE_MISMATCH", "type": "ValueError", "audit": {"rank": 0, "owner": null, "active_hooks": 0, "installed_dispatchers": 449, "installed_kv_dispatchers": 48, "kv_leases": 0, "method_pins": 0, "snapshots": 0, "native_regions": 0, "hccl_state": 0, "hccl_buffer_bytes": 0, "hccl_library_sha256": null, "pending": 0, "recovery_required": false}}, {"ok": false, "rank": 1, "code": "B3_TRACE_REFERENCE_MISMATCH", "type": "ValueError", "audit": {"rank": 1, "owner": null, "active_hooks": 0, "installed_dispatchers": 449, "installed_kv_dispatchers": 48, "kv_leases": 0, "method_pins": 0, "snapshots": 0, "native_regions": 0, "hccl_state": 0, "hccl_buffer_bytes": 0, "hccl_library_sha256": null, "pending": 0, "recovery_required": false}}], "elapsed_seconds": 0.7581852972507477, "service_healthy": true, "state_unchanged": true, "scheduler_paused": false, "mode": "acceptance", "public_name": "weight.precision", "source_metadata": {"internal_name": "generic.weight.precision", "kind": "generic", "source_rows": [], "b2_old_names": [], "group": "\u6587\u672c", "internal_names": ["generic.weight.precision"]}}|
|activation.bitflip_sign|generic.activation.bitflip_sign|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|activation.bitflip_exponent|generic.activation.bitflip_exponent|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|activation.zero|generic.activation.zero|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|activation.nan|generic.activation.nan|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|activation.inf|generic.activation.inf|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|activation.random|generic.activation.random|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|activation.precision|generic.activation.precision|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.bitflip_sign|generic.kv.bitflip_sign|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|kv.bitflip_exponent|generic.kv.bitflip_exponent|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.zero|generic.kv.zero|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|kv.nan|generic.kv.nan|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|kv.random|generic.kv.random|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|kv.precision|generic.kv.precision|文本|FAILED_UNREGISTERED|ValueError: B3_TRACE_REVIEW_INCOMPLETE|
|logits.nan|generic.logits.nan|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|logits.inf|generic.logits.inf|文本|C22_REVIEW_PASSED_SURVEY_ONLY||
|logits.random|generic.logits.random|文本|C22_REVIEW_PASSED_SURVEY_ONLY||

负责人最新决定：c22 全部结果仅作验收路径摸底；已审查的 c22 L3 记录保留，不能迁移到 c23。65 项统一在 c23 重跑和登记。视觉三个内部配方须分别说明同位置依据。冻结产品仍是 dedicated-candidate，没有改写生产准入表。

独立复审40/40通过：身份、逐请求归属、trace、完整logits恢复和负例原件检查均通过。索引 c22-independent-review-index.json；不迁移到c23。
