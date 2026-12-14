故障变体 | 能否开启 | 写入 | 实际消费 | 输出变化 | 恢复 | 适配成本 | 验证程度 | 入口
--- | --- | --- | --- | --- | --- | --- | --- | ---
b3.row10.batch_scale_crowding | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  当前配置下全部候选违反条件，详见逐位置证据
b3.row10.scale_overestimate | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row11.activation_requant | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row12.vocabulary_collapse | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row14.key_floating_quant.head_post | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row14.key_floating_quant.head_pre | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row14.key_floating_quant.token_post | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row14.key_floating_quant.token_pre | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row14.key_integer_quant.head_post | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row14.key_integer_quant.head_pre | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row14.key_integer_quant.token_post | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row14.key_integer_quant.token_pre | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row15.alias_write_loss | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row16.visual_compute_precision | 否 | 待核 | 待核 | 待核 | 待核 | 确实不适用 | 未确认 | 开发试验扩展  配置禁用图片且两 rank 均未发现视觉塔
b3.row17.spatial_padding | 否 | 待核 | 待核 | 待核 | 待核 | 确实不适用 | 未确认 | 开发试验扩展  配置禁用图片且两 rank 均未发现视觉塔
b3.row17.visual_output_gain | 否 | 待核 | 待核 | 待核 | 待核 | 确实不适用 | 未确认 | 开发试验扩展  配置禁用图片且两 rank 均未发现视觉塔
b3.row18.norm_output | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row19.accumulation_precision | 已验证，待绑定 | 是 | 是 | 是 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row2.weight_bit_corruption | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row2.weight_requant | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row20.input_buffer_swap | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row20.visual_operand_cast | 否 | 待核 | 待核 | 待核 | 待核 | 确实不适用 | 未确认 | 开发试验扩展  配置禁用图片且两 rank 均未发现视觉塔
b3.row20.visual_operand_quant | 否 | 待核 | 待核 | 待核 | 待核 | 确实不适用 | 未确认 | 开发试验扩展  配置禁用图片且两 rank 均未发现视觉塔
b3.row21.weight_scale_corruption | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row22.position_row_swap | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row23.nonfinite_projection | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row24.sampling_noise_bias | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row26.attention_destination | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row28.attention_denominator_proxy | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row3.activation_precision | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row30.norm_variance_over | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row30.norm_variance_under | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row31.requant_path | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row31.scale_transfer_corruption | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row32.visual_compute_precision | 否 | 待核 | 待核 | 待核 | 待核 | 确实不适用 | 未确认 | 开发试验扩展  配置禁用图片且两 rank 均未发现视觉塔
b3.row32.visual_input_quant | 否 | 待核 | 待核 | 待核 | 待核 | 确实不适用 | 未确认 | 开发试验扩展  配置禁用图片且两 rank 均未发现视觉塔
b3.row37.rounding_bias | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row38.communication_quant.entry | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
b3.row38.communication_quant.native | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row39.accumulation_range | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row40.kv_misdirect.cross_block | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row40.kv_misdirect.in_block | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row41.kv_tail_corruption | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row6.position_clip | 否 | 待核 | 待核 | 待核 | 待核 | 待核 | 未确认 | 开发试验扩展  匹配器缺口
b3.row7.mlp_contribution_loss | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row7.projection_input_loss | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
b3.row9.quant_saturation | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
generic.activation.bitflip_exponent | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.activation.bitflip_sign | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.activation.inf | 已验证，待绑定 | 是 | 是 | 是 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.activation.nan | 已验证，待绑定 | 是 | 是 | 是 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.activation.precision | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.activation.random | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.activation.zero | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.kv.bitflip_exponent | 已验证，待绑定 | 是 | 是 | 是 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
generic.kv.bitflip_sign | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
generic.kv.nan | 已验证，待绑定 | 是 | 是 | 是 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
generic.kv.precision | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
generic.kv.random | 已验证，待绑定 | 是 | 是 | 是 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
generic.kv.zero | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 只改映射 | 小样实测 | 正式 dcat 入口
generic.logits.inf | 已验证，待绑定 | 是 | 是 | 是 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.logits.nan | 已验证，待绑定 | 是 | 是 | 是 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.logits.random | 已验证，待绑定 | 是 | 是 | 是 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.weight.bitflip_sign | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.weight.precision | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.weight.random | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
generic.weight.zero | 已验证，待绑定 | 是 | 是 | 否 | 已恢复 | 直接复用 | 小样实测 | 正式 dcat 入口
小样 dummy 权重，输出变化只作为已消费的旁证
