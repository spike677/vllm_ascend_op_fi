# DeepSeek V4.1 A2 TP2 EP2 四层量化小样固定参考评分

独立测量有 96/428 个生成位置可比。每个窗口按自身基线取参考答案，跨版本结果分列。这些数值描述样本变化，机理、状态恢复和正式资格分别复核。

三阶段依次为基线、故障和清理后。每个样本按输入 token、choice index、位置和完整前缀对齐，三阶段共用有效位置。NLL 按有效 token 数加权，PPL 为 exp(NLL)。ΔNLL 和 PPL 比值比较故障和基线，清理后的差值与比值见逐项 JSON。回答与 token 列计自由生成变化的样本数。

完整向量由两个 rank 对照，离线按 FP64 归一化。API 只复用实际返回的同一 token 分数。不同 token 的首位置仅在参考分数已证实时保留，之后的不同前缀全部排除。缺分、无效分、非有限值均不填零。短生成的部分评分只描述共同可比区间。

小样关闭了分词器初始化。文本不可读时仅记录 token，真实权重的语义效果待现场测量。

## 独立测量

|行|公开名及版本|原件|样本|位置|NLL 三阶段|PPL 三阶段|ΔNLL|PPL 比值|回答 / token|数值检查|未计位置|
|---:|---|---|---:|---:|---|---|---:|---:|---|---|---|
|2|weight.requant_bias 2.0.0|[vme7](vme7-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|3|activation.swiglu_precision 3.0.0|[vse25](vse25-scores.json)|3/3|12/12|11.769632 / 11.769632 / 11.769632|129266.584962 / 129266.595235 / 129266.584962|0.000000|1.000000|不可读 / 0|所选分数有限|齐|
|6|rope.position_clip 2.0.0|[vle8](vle8-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|6|rope.position_clip 2.0.0|[vle9](vle9-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|7|mlp.contribution_loss 3.0.0|[vme18](vme18-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|7|moe.expert_overflow 1.0.0|[vre21](vre21-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|7|moe.expert_overflow 1.0.0|[vre24](vre24-scores.json)|3/3|12/12|11.769632 / 11.769632 / 11.769632|129266.584962 / 129266.584962 / 129266.584962|0.000000|1.000000|不可读 / 0|所选分数有限|齐|
|9|quant.saturation 2.0.0|[vme7](vme7-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|10|quant.batch_scale_crowding 2.0.0|[vme7](vme7-scores.json)|0/8|0/32|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×32|
|10|quant.scale_overestimate 2.0.0|[vme7](vme7-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|11|quant.activation_requant 2.0.0|[vme7](vme7-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|12|lm_head.vocabulary_collapse 3.0.0|[vhe27](vhe27-scores.json)|3/3|12/12|11.769632 / 11.769632 / 11.769632|129266.584962 / 129266.584962 / 129266.584962|0.000000|1.000000|不可读 / 0|所选分数有限|齐|
|13|moe.router_round 1.0.0|[vre21](vre21-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|13|moe.router_round 1.0.0|[vre24](vre24-scores.json)|3/3|12/12|11.769632 / 11.769632 / 11.769632|129266.584962 / 129266.584962 / 129266.584962|0.000000|1.000000|不可读 / 0|所选分数有限|齐|
|14|kv.key_quant.int4.token_post 2.1.0|[vke15](vke15-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|15|attention.alias_write_loss 2.0.0|[vke15](vke15-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|18|norm.output_gain 2.0.0|[vte8](vte8-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|19|lm_head.accumulation_precision 3.0.0|[voe28](voe28-scores.json)|3/3|12/12|11.769632 / 11.769632 / 11.769632|129266.584962 / 129266.595235 / 129266.584962|0.000000|1.000000|不可读 / 0|所选分数有限|齐|
|20|projection.input_buffer_swap 2.0.0|[vme7](vme7-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|21|weight.scale_corruption 2.0.0|[vme7](vme7-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|22|rope.position_row_swap 2.0.0|[vte8](vte8-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|22|rope.position_row_swap 2.0.0|[vte9](vte9-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|23|projection.nonfinite 3.1.0|[vne29c](vne29c-scores.json)|0/3|0/12|—|—|—|—|不可读 / 3|无完整分数|TARGET_SCORE_MISSING×3、PREFIX_DIVERGED×9|
|23|projection.nonfinite 3.2.0|[vne31](vne31-scores.json)|0/3|0/12|—|—|—|—|不可读 / 3|无完整分数|TARGET_SCORE_MISSING×3、PREFIX_DIVERGED×9|
|24|sampling.noise_bias 3.1.0|[vse32](vse32-scores.json)|0/3|0/12|—|—|—|—|不可读 / 3|所选分数有限|TARGET_SCORE_MISSING×3、PREFIX_DIVERGED×9|
|26|attention.destination_misdirect 3.0.0|[vde37](vde37-scores.json)|3/3|12/12|11.769632 / 11.769632 / 11.769632|129266.584962 / 129266.605508 / 129266.584962|0.000000|1.000000|不可读 / 0|所选分数有限|齐|
|28|attention.denominator_proxy 3.0.0|[vbe38](vbe38-scores.json)|3/3|12/12|11.769632 / 11.769632 / 11.769632|129266.584962 / 129266.584962 / 129266.584962|0.000000|1.000000|不可读 / 0|所选分数有限|齐|
|30|norm.variance_over 2.0.0|[vte8](vte8-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|30|norm.variance_under 2.0.0|[vte8](vte8-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|31|quant.scale_transfer_corruption 2.0.0|[vme7](vme7-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|37|quant.rounding_bias 2.0.0|[vme7](vme7-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|39|matmul.accumulation_range 3.0.0|[vxe36](vxe36-scores.json)|0/3|0/12|—|—|—|—|不可读 / 3|无完整分数|TARGET_SCORE_MISSING×3、PREFIX_DIVERGED×9|
|40|kv.misdirect.in_block 2.1.0|[vke15](vke15-scores.json)|0/3|0/12|—|—|—|—|不可读 / 0|无完整分数|TARGET_SCORE_MISSING×12|
|41|kv.tail_corruption 3.1.0|[vte41](vte41-scores.json)|3/3|12/12|11.769632 / 11.769632 / 11.769632|129266.584962 / 129266.584962 / 129266.584962|0.000000|1.000000|不可读 / 0|所选分数有限|齐|

## 补测范围

以下缺口只涉及效果。相同语义、制品与部署可复用已有证据。需要完整参考长度时，在独立测量中固定基线前缀逐位取分。

- vme7 补参考 token 分数。weight.requant_bias、quant.saturation、quant.batch_scale_crowding、quant.scale_overestimate、quant.activation_requant、projection.input_buffer_swap、weight.scale_corruption、quant.scale_transfer_corruption、quant.rounding_bias。
- vte8 补参考 token 分数。norm.output_gain、rope.position_row_swap、norm.variance_over、norm.variance_under。
- vle8 补参考 token 分数。rope.position_clip。
- vte9 补参考 token 分数。rope.position_row_swap。
- vle9 补参考 token 分数。rope.position_clip。
- vke15 补参考 token 分数。kv.key_quant.int4.token_post、attention.alias_write_loss、kv.misdirect.in_block。
- vme18 补参考 token 分数。mlp.contribution_loss。
- vre21 补参考 token 分数。moe.expert_overflow、moe.router_round。
- vne29c 补参考 token 分数。projection.nonfinite。
- vne31 补参考 token 分数。projection.nonfinite。
- vse32 补参考 token 分数。sampling.noise_bias。
- vxe36 补参考 token 分数。matmul.accumulation_range。

[制品、部署、原件摘要与分项结果](v41-effect62.json)
