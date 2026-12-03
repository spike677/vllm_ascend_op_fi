# B.1 典型演示选择

每行选一个现有变体；计划不等于已完成截图。当前窗口只演练第7、14、18行，其余profile另行启动，不扩大本次资格。

| 库行 | 机制 | 展示 | 理由 / 状态 |
|---|---|---|---|
| 1 | — | 不演示 | 不执行；OUTSIDE_49 |
| 2 | external.row2_faulty_requant | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 3 | 3.act_fn_output_mantissa3_round | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 4 | — | 不演示 | 不执行；OUTSIDE_49 |
| 5 | — | 不演示 | 不执行；OUTSIDE_49 |
| 6 | external.row6_rope_clip4096 | NLL / PPL | 需实际位置达到4096的8K请求，不能用短prompt演示替代；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 7 | external.module_input_gain | 推理异常（须实测） | 输入gain预计可放大最终回答变化，实际演练确认后才作为异常文本证据；B1_THREE_CASE_REHEARSAL_PENDING |
| 8 | — | 不演示 | 转V4；OUTSIDE_49 |
| 9 | external.quant_result_saturation | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 10 | quant.batch_shared_scale | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 11 | 11.faulty_requant_half | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 12 | external.row12_lm_head_weight | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 13 | — | 不演示 | 转V4；OUTSIDE_49 |
| 14 | external.row14_int8_token_post | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；B1_THREE_CASE_REHEARSAL_PENDING |
| 15 | 15.alias_detach | NLL / PPL | 别名断开有不确定性，保留真实命中与恢复；不要求fault数值重复；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 16 | external.conv3d_compute_downcast | NLL / PPL | 需真实图片产品请求和视觉专用profile；当前三行文本演示不替代视觉实测；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 17 | 17.spatial_padding | NLL / PPL | 需真实图片产品请求和视觉专用profile；当前三行文本演示不替代视觉实测；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 18 | 18.variance_under4 | 推理异常与 NLL / PPL | 历史原4题出现乱码；本轮仍须实际确认异常，不能只看文本不同；B1_THREE_CASE_REHEARSAL_PENDING |
| 19 | external.row19_bf16_reverse_splitk | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 20 | 20.buffer_substitute | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 21 | external.row21_param_perturb | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 22 | 22.wrong_row | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 23 | 39.output_proxy | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 24 | external.row24_exponential_noise | 采样变化 | 只改采样得分，模型NLL/PPL不变；报告采样概率与token，不能冒称logits故障；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 25 | — | 不演示 | 不执行；OUTSIDE_49 |
| 26 | 26.fia_destination | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 27 | 15.alias_detach | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 28 | 28.fia.query_partition_proxy | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 29 | — | 不演示 | 负责人决定：当前v1闭环后实现第29行；OUTSIDE_49 |
| 30 | 18.variance_over4 | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 31 | 31.scale_transfer_break | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 32 | 32.conv3d_input_e4m3range_fakequant | NLL / PPL | 需真实图片产品请求和视觉专用profile；当前三行文本演示不替代视觉实测；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 33 | — | 不演示 | 暂缓；OUTSIDE_49 |
| 34 | — | 不演示 | 暂缓；OUTSIDE_49 |
| 35 | 28.fia.query_partition_proxy | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 36 | — | 不演示 | 不执行；OUTSIDE_49 |
| 37 | external.row37_rounding_trunc | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 38 | external.row38_entry_int8 | NLL / PPL | 需通信profile及16-token测量，当前文本演示不授予通信扩展测量资格；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 39 | 39.matmul_range | 非有限值与回答变化 | 保留非有限值数量及位置；NLL/PPL不可定义时写null，不造有限指标；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 40 | external.row40_in_block | 非有限值与回答变化 | 保留非有限值数量及位置；NLL/PPL不可定义时写null，不造有限指标；FUTURE_DEMO_PLAN_NOT_EXECUTED |
| 41 | 41.tail_column | NLL / PPL | 用原4题完整logits逐位置比较，避免把短回答差异等同答错；FUTURE_DEMO_PLAN_NOT_EXECUTED |
