# 文本 profile 三循环审查结果

组合：A2 Ascend910B4、Qwen3.8 W8A8、0.26、CANN 9.1.0、TP2、eager。状态只到三循环及收尾审查；35项尚待最终RF证据链与L3，1项v1关闭。

每项完整八项计数、两个owner、A/B/B三循环、消费者及恢复原件见汇总JSON里的summary和original_index。下表首循环计数仅便于核对，不代替其余循环。

| 机制 | 实际通过发布 | 目标数 | rank0 changed/applied | rank1 changed/applied | 首循环 failed |
|---|---|---:|---:|---:|---:|
|external.row14_int8_token_post|R1|16|1024/1024|1024/1024|0|
|external.row2_faulty_requant|R1|1|1/1|1/1|0|
|external.row40_in_block|R1|16|1024/1024|1024/1024|0|
|external.row12_lm_head_weight|R1|1|1/1|0/0|0|
|external.row2_param_perturb|R1|1|1/1|1/1|0|
|3.act_fn_output_mantissa3_round|R1|64|4096/4096|4096/4096|0|
|external.module_input_gain|R1|304|19456/19456|19456/19456|0|
|external.mlp_output_rows|R1|64|4096/4096|4096/4096|0|
|external.quant_result_saturation|R1|304|19456/19456|19456/19456|0|
|10.qmm_pertoken_scale_gain|R1|304|19456/19456|19456/19456|0|
|11.faulty_requant_half|R1|304|19456/19456|19456/19456|0|
|external.row14_int8_head_post|R1|16|1024/1024|1024/1024|0|
|external.row14_fp8_token_post|R1|16|1024/1024|1024/1024|0|
|external.row14_fp8_head_post|R1|16|1024/1024|1024/1024|0|
|external.row14_int8_token_pre_saturating|R1|16|1024/1024|1024/1024|0|
|external.row14_int8_head_pre_saturating|R1|16|1024/1024|1024/1024|0|
|external.row14_fp8_token_pre_saturating|R1|16|1024/1024|1024/1024|0|
|external.row14_fp8_head_pre_saturating|R1|16|1024/1024|1024/1024|0|
|18.api_half|R1|161|10298/10304|10298/10304|0|
|external.row19_bf16_reverse_splitk|R1|1|26/64|30/64|0|
|20.buffer_substitute|R1|304|19456/19456|19456/19456|0|
|external.row21_param_perturb|R1|1|1/1|1/1|0|
|22.wrong_row|R1|16|1024/1024|1024/1024|0|
|39.output_proxy|R1|304|19456/19456|19456/19456|0|
|26.fia_destination|R1|16|1024/1024|1024/1024|0|
|28.fia.query_partition_proxy|R1|16|256/256|208/256|0|
|18.variance_over4|R1|161|10304/10304|10304/10304|0|
|18.variance_under4|R1|161|10304/10304|10304/10304|0|
|31.scale_transfer_break|R1|1|64/64|64/64|0|
|31.dequant_requant_path|R1|1|64/64|64/64|0|
|external.row37_rounding_trunc|R1|304|19456/19456|19456/19456|0|
|39.matmul_range|R1|176|11232/11264|11234/11264|0|
|external.row40_cross_block|R1|16|1024/1024|1024/1024|0|
|41.tail_column|R1|16|768/768|768/768|0|
|external.row24_exponential_noise|R6|1|32/32|32/32|0|

关闭项：`15.alias_detach`。同一自然ND视图写入丢失机制两次确认均在首decode读到不同未写base旧字节，三循环hidden/logits不一致。完整恢复可证明，确定性契约不能证明；不清零、不重放、不缩范围。依据 `R6-alias-v1-closed.json`。

适用范围：41只覆盖真实paged decode；28 query proxy只覆盖fresh prefill；39mr仅已审查W8A8本地列分片。未符合调用条件的观测不计applied。changed小于applied是合法数值相同，不隐去failed。

效果边界：39op和row40 cross-block出现非有限logits，NLL/PPL/KL不能计算时保留null；有限子集指标不得代表整个非有限轨迹。row24按既定采样专用语义观察真实sampling score，模型logits及本批4-token文本没变，不宣称回答退化。4-token截断答案不按一般准确率结论解释。

派生完整效果和实际目标清单：`experiments/q38_a2_full_20261201/text-profile-effects-census-r1-r6.json`。目标行数由各机制实际命中列表汇总为3147，不等于唯一模型层数。该JSON与本页都不授予正式资格。
