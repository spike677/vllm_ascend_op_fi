# 冻结截图典型清单

仅7、14、18三行已演练；其他是后续profile计划，不能称已截图。

|库行|变体|展示|理由/状态|
|---|---|---|---|
|1|—|不演示|不执行；OUTSIDE_49|
|2|external.row2_faulty_requant|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|3|3.act_fn_output_mantissa3_round|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|4|—|不演示|不执行；OUTSIDE_49|
|5|—|不演示|不执行；OUTSIDE_49|
|6|external.row6_rope_clip4096|NLL / PPL|需实际位置达到4096的8K请求，不能用短prompt演示替代；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|7|external.module_input_gain|NLL / PPL|最终B.1实测本排序题回答未变；原4题NLL/PPL精确匹配历史。不得冒称本题回答异常。；B1_NUMERICAL_DEMO_VERIFIED|
|8|—|不演示|转V4；OUTSIDE_49|
|9|external.quant_result_saturation|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|10|quant.batch_shared_scale|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|11|11.faulty_requant_half|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|12|external.row12_lm_head_weight|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|13|—|不演示|转V4；OUTSIDE_49|
|14|external.row14_int8_token_post|NLL / PPL|最终B.1实测本排序题回答未变；原4题NLL/PPL精确匹配历史。不得冒称本题回答异常。；B1_NUMERICAL_DEMO_VERIFIED|
|15|15.alias_detach|NLL / PPL|别名断开有不确定性，保留真实命中与恢复；不要求fault数值重复；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|16|external.conv3d_compute_downcast|NLL / PPL|需真实图片产品请求和视觉专用profile；当前三行文本演示不替代视觉实测；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|17|17.spatial_padding|NLL / PPL|需真实图片产品请求和视觉专用profile；当前三行文本演示不替代视觉实测；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|18|18.variance_under4|推理异常与 NLL / PPL|最终B.1排序演示出现乱码，clean后回答精确恢复；原4题数值一致。；B1_ABNORMAL_TEXT_DEMO_VERIFIED|
|19|external.row19_bf16_reverse_splitk|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|20|20.buffer_substitute|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|21|external.row21_param_perturb|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|22|22.wrong_row|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|23|39.output_proxy|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|24|external.row24_exponential_noise|采样变化|只改采样得分，模型NLL/PPL不变；报告采样概率与token，不能冒称logits故障；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|25|—|不演示|不执行；OUTSIDE_49|
|26|26.fia_destination|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|27|15.alias_detach|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|28|28.fia.query_partition_proxy|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|29|—|不演示|负责人决定：当前v1闭环后实现第29行；OUTSIDE_49|
|30|18.variance_over4|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|31|31.scale_transfer_break|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|32|32.conv3d_input_e4m3range_fakequant|NLL / PPL|需真实图片产品请求和视觉专用profile；当前三行文本演示不替代视觉实测；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|33|—|不演示|暂缓；OUTSIDE_49|
|34|—|不演示|暂缓；OUTSIDE_49|
|35|28.fia.query_partition_proxy|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|36|—|不演示|不执行；OUTSIDE_49|
|37|external.row37_rounding_trunc|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|38|external.row38_entry_int8|NLL / PPL|需通信profile及16-token测量，当前文本演示不授予通信扩展测量资格；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|39|39.matmul_range|非有限值与回答变化|保留非有限值数量及位置；NLL/PPL不可定义时写null，不造有限指标；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|40|external.row40_in_block|非有限值与回答变化|保留非有限值数量及位置；NLL/PPL不可定义时写null，不造有限指标；FUTURE_DEMO_PLAN_NOT_EXECUTED|
|41|41.tail_column|NLL / PPL|用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED|
