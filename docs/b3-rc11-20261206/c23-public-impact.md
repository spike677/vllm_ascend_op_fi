# c23 逐公开项的影响与重测范围

候选源码清单 `0f8fa3d93359ae79ea54a8f540f63dd8cedc93b2605297c76e9e5cfeb5cb748c`。65 个公开名 / 67 内部配方映射见同名 JSON，含每个内部配方参数、SHA 和视觉合并依据。

公开名称、配方参数、原语、Native、底层写入与恢复没有变化。共同 runtime 文件变化限验收分支，日常执行结构逐函数核对见 draft-byte-proof.json。表中“文件有验收改动”不能解释成日常数学改变：其调用仅在 acceptance 模式进入。相反，仅文件字节相同也不能单独证明运行结果，所有 65 项仍在 c23 重新跑 L3。

30 项覆盖参考值改变、第 26 行 trace、第 21 行 scale 证据和 KV 写入取证变化，重做 c22/c23 同部署、同请求序列的完整 logits 对照。其余 35 项的机制模块原字节或对应共享日常分支结构保持一致，新增参考不会在 daily 模式执行；这些项不迁移 c22 验收资格，仍重新做 c23 L3。30 项同部署日常对照及封存复核已全部通过，见 c23-daily-comparison.md；全部 65 项 L3 仍在 c23 重新执行。

|公开名|机制模块|模块字节|日常逐位对照|L3|
|---|---|---|---|---|
|weight.requant_bias|weights.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|weight.sign_corruption|weights.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|activation.swiglu_precision|runtime.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|rope.position_clip|rope.py|原字节|结构/字节证明|本轮重跑|
|projection.input_attenuation|quant.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|mlp.contribution_loss|runtime.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|quant.saturation|quant.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|quant.batch_scale_crowding|quant.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|quant.scale_overestimate|quant.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|quant.activation_requant|quant.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|lm_head.vocabulary_collapse|weights.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|kv.key_quant.int4.token_post|runtime.py、primitives.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.key_quant.int4.head_post|runtime.py、primitives.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.key_quant.fp8_coarse.token_post|runtime.py、primitives.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.key_quant.fp8_coarse.head_post|runtime.py、primitives.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.key_quant.int4.token_pre|runtime.py、primitives.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.key_quant.int4.head_pre|runtime.py、primitives.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.key_quant.fp8_coarse.token_pre|runtime.py、primitives.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.key_quant.fp8_coarse.head_pre|runtime.py、primitives.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|attention.alias_write_loss|alias.py|原字节|结构/字节证明|本轮重跑|
|vision.compute_precision|vision.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|vision.spatial_padding|vision.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|vision.output_gain|runtime.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|norm.output_gain|runtime.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|lm_head.accumulation_precision|matmul.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|projection.input_buffer_swap|native.py|原字节|结构/字节证明|本轮重跑|
|vision.operand_quant|vision.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|weight.scale_corruption|weights.py、primitives.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|rope.position_row_swap|rope.py|原字节|结构/字节证明|本轮重跑|
|projection.nonfinite|runtime.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|sampling.noise_bias|sampling.py|原字节|结构/字节证明|本轮重跑|
|attention.destination_misdirect|row26.py、native.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|attention.denominator_proxy|attention.py|原字节|结构/字节证明|本轮重跑|
|norm.variance_over|runtime.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|norm.variance_under|runtime.py、primitives.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|quant.scale_transfer_corruption|quant.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|quant.requant_path|quant.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|vision.input_quant|vision.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|quant.rounding_bias|quant.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|comm.allreduce_quant.entry|communication.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|comm.allreduce_quant.native|communication.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|matmul.accumulation_range|quant.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|kv.misdirect.in_block|runtime.py、primitives.py、kv_misdirect.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.misdirect.cross_block|runtime.py、primitives.py、kv_misdirect.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.tail_corruption|native.py|原字节|结构/字节证明|本轮重跑|
|weight.bitflip_sign|weights.py、primitives.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|weight.zero|weights.py、primitives.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|weight.random|weights.py、primitives.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|weight.precision|weights.py、primitives.py、generic.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|activation.bitflip_sign|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|activation.bitflip_exponent|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|activation.zero|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|activation.nan|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|activation.inf|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|activation.random|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|activation.precision|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.bitflip_sign|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.bitflip_exponent|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.zero|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.nan|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.random|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|kv.precision|runtime.py、primitives.py、generic.py|文件有验收改动；日常结构相同|本轮必测|本轮重跑|
|logits.nan|runtime.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|logits.inf|runtime.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|
|logits.random|runtime.py、generic.py|文件有验收改动；日常结构相同|结构/字节证明|本轮重跑|

最终候选已改为 full-c23-r2；此前 r1 日常和 L3 原件只作历史记录。30 项日常对照在 a14 重跑，65 项 L3 在 a15–a18 重新采集。weight.precision 的参考新增私有 ND 转换，原参数和日常公式不变。

最终 r2 的 a06→a14 日常对照已独立复核：30/30 项基线、故障、恢复的完整 logits 及回答逐位一致；回执 SHA 28e6ffad0ccb4297d15d8ba6d2a7c354af9b0f55f83502a86beee85e249974af。此结论不等于完成 L3 登记。
