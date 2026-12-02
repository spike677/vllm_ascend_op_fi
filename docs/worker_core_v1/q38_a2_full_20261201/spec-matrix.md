# Qwen3.8 A2 完整版 v1：41行规格矩阵

开发波次通过不等于最终统一身份通过；库行与公共编号不同。原文、来源SHA与逐份审查索引见同名JSON。

|库行|决定|机制|故障类|当前状态|波次|
|---|---|---|---|---|---|
|1|CONFIG_ONLY|—|X.param|不执行|文档/范围关闭|
|2|MECHANISM|external.row2_faulty_requant, external.row2_param_perturb|W.quant|已有部分命名变体开发证据；最终统一身份未验收|W5 + P4|
|3|MECHANISM|3.act_fn_output_mantissa3_round|A.precision|k=3 A2 TP2 三循环开发验证通过；旧 FP16 档保留 E0；最终统一身份未验收|W2 + P4|
|4|CONFIG_ONLY|—|X.quant|不执行|文档/范围关闭|
|5|NOEXEC|—|X.state|不执行|文档/范围关闭|
|6|MECHANISM|external.row6_rope_clip4096|I.address|已有A2证据；最终身份须重跑|P4|
|7|MECHANISM|external.module_input_gain, external.mlp_output_rows|A.perturb / O.perturb|已有部分命名变体开发证据；最终统一身份未验收|W3 + P4|
|8|DEFER|—|I.address|转V4|文档/范围关闭|
|9|MECHANISM|external.quant_result_saturation|A.quant|已有部分命名变体开发证据；最终统一身份未验收|W1 + P4|
|10|MECHANISM|quant.batch_shared_scale, external.quant_argument_rowscale|A.quant|已有部分命名变体开发证据；最终统一身份未验收|W1 + P4|
|11|MECHANISM|external.row11_faulty_requant|A.quant|需要实现/真实模型接线|W1 + P4|
|12|MECHANISM|external.row12_lm_head_weight|W.perturb|已有部分命名变体开发证据；最终统一身份未验收|W5 + P4|
|13|DEFER|—|R.quant|转V4|文档/范围关闭|
|14|MECHANISM|14.kv_rope_quant_loss|K.precision|已有A2证据；最终身份须重跑|P4|
|15|MECHANISM|15.alias_detach|M.storage|已有部分命名变体开发证据；最终统一身份未验收|P4|
|16|MECHANISM|external.conv3d_compute_downcast|O.precision|已有部分命名变体开发证据；最终统一身份未验收|W2 + P4|
|17|MECHANISM|17.spatial_padding, external.conv3d_output_gain|O.param / O.perturb|已有部分命名变体开发证据；最终统一身份未验收|W3 + P4|
|18|MECHANISM|18.api_half|A.perturb|已有部分命名变体开发证据；最终统一身份未验收|P4|
|19|MECHANISM|external.row19_bf16_reverse_splitk|O.accumulate|已有部分命名变体开发证据；最终统一身份未验收|W3 + P4|
|20|MECHANISM|20.buffer_substitute, 20.operator_input_precision_transform|M.storage / A.precision|已有部分命名变体开发证据；最终统一身份未验收|W2 + P4|
|21|MECHANISM|external.row21_param_perturb|W.perturb|已有部分命名变体开发证据；最终统一身份未验收|W5 + P4|
|22|MECHANISM|22.wrong_row|I.address|已有部分命名变体开发证据；最终统一身份未验收|P4|
|23|MECHANISM|39.output_proxy|O.perturb|已有A2证据；最终身份须重跑|P4|
|24|MECHANISM|external.row24_exponential_noise|R.perturb|已有部分命名变体开发证据；最终统一身份未验收|W4 + P4|
|25|NOEXEC|—|C.comm|不执行|文档/范围关闭|
|26|MECHANISM|26.fia_destination|M.storage|已有部分命名变体开发证据；最终统一身份未验收|P4|
|27|MECHANISM|15.alias_detach|M.storage|已有部分命名变体开发证据；最终统一身份未验收|P4|
|28|MECHANISM|28.fia.query_partition_proxy|O.accumulate|已有A2证据；最终身份须重跑|P4|
|29|NOEXEC|—|X.state|不执行|文档/范围关闭|
|30|MECHANISM|18.variance_over4, 18.variance_under4|A.perturb|已有部分命名变体开发证据；最终统一身份未验收|P4|
|31|MECHANISM|31.scale_transfer_break, 31.dequant_requant_path|A.quant|已有部分命名变体开发证据；最终统一身份未验收|P4|
|32|MECHANISM|external.conv3d_input_cast, external.conv3d_internal_recompute|A.precision / O.precision|已有部分命名变体开发证据；最终统一身份未验收|W2 + P4|
|33|DEFER|—|O.accumulate|暂缓|文档/范围关闭|
|34|DEFER|—|O.accumulate|暂缓|文档/范围关闭|
|35|MECHANISM|28.fia.query_partition_proxy|O.accumulate|已有A2证据；最终身份须重跑|P4|
|36|NOEXEC|—|X.param|不执行|文档/范围关闭|
|37|MECHANISM|external.row37_rounding_trunc|A.quant|已有部分命名变体开发证据；最终统一身份未验收|W1 + P4|
|38|MECHANISM|38.communication_entry, 38.native_hccl|C.comm|已有部分命名变体开发证据；最终统一身份未验收|P4|
|39|MECHANISM|39.matmul_range|O.accumulate|已有部分命名变体开发证据；最终统一身份未验收|P4|
|40|MECHANISM|40.kv_update_misdirect|K.address|已有A2证据；最终身份须重跑|P4|
|41|MECHANISM|41.tail_column|K.storage|已有部分命名变体开发证据；最终统一身份未验收|P4|
