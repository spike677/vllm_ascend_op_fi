# 范围观察逐项进度（不改变资格）

仅由已封存原件的独立复核汇总；运行中的场景以 overnight-state 为准。复核完成不必然代表接口效果可见。

| 代表项 | profile | 长输入 | 256 token | 双提交 |
|---|---|---|---|---|
| external.row2_faulty_requant | text | 复核完成，接口有变化 | 复核完成，接口有变化 | 复核完成，接口有变化 |
| external.row2_param_perturb | text | 复核完成，接口有变化 | 复核完成，接口有变化 | 复核完成，接口有变化 |
| 3.act_fn_output_mantissa3_round | text | 失败已记录 | 失败已记录 | 复核完成，接口有变化 |
| external.row6_rope_clip4096 | 8k | 范围拒绝（未注入） | 范围拒绝（未注入） | 范围拒绝（未注入） |
| 18.api_half | text | 失败已记录 | 复核完成，接口有变化 | 复核完成，接口有变化 |
| external.mlp_output_rows | text | 失败已记录 | 复核完成，接口有变化 | 复核完成，接口有变化 |
| external.quant_result_saturation | text | 失败已记录 | 失败已记录 | 复核完成，接口有变化 |
| quant.batch_shared_scale | b8 | 失败已记录 | 复核完成，接口无变化 | 复核完成，接口有变化 |
| external.row14_int8_token_post | text | 复核完成，接口有变化 | 复核完成，接口有变化 | 复核完成，接口有变化 |
| 15.alias_detach | text | 失败已记录 | 复核完成，接口有变化 | 复核完成，接口有变化 |
| external.conv3d_compute_downcast | vision | 技术身份阻塞，未测 | 技术身份阻塞，未测 | 技术身份阻塞，未测 |
| 17.spatial_padding | vision | 技术身份阻塞，未测 | 技术身份阻塞，未测 | 技术身份阻塞，未测 |
| external.conv3d_output_gain | vision | 技术身份阻塞，未测 | 技术身份阻塞，未测 | 技术身份阻塞，未测 |
| external.row19_bf16_reverse_splitk | text | 失败已记录 | 复核完成，接口无变化 | 复核完成，接口无变化 |
| 20.operator_input_precision_transform | vision | 技术身份阻塞，未测 | 技术身份阻塞，未测 | 技术身份阻塞，未测 |
| 22.wrong_row | text | 失败已记录 | 复核完成，接口有变化 | 复核完成，接口有变化 |
| external.row24_exponential_noise | text | 刺激无效 | 复核完成，接口无变化 | 复核完成，接口无变化 |
| external.row38_entry_int8 | communication | 失败已记录 | 复核完成，接口有变化 | 复核完成，接口有变化 |
| external.row40_in_block | text | 失败已记录 | 失败已记录 | 失败已记录 |
| 41.tail_column | text | 失败已记录 | 复核完成，接口有变化 | 复核完成，接口有变化 |

普通/持久文本的双提交被宿主串行化，不当作模型级并行；B8按匹配并发对照单列。完整SHA与证据索引见同名JSON。
