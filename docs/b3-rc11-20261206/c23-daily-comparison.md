# c23 日常完整 logits 对照结果

30/30 项通过：同一模型、软件栈、实际部署、八题顺序与 4/8 token 请求；基线、故障、恢复三阶段的回答及双 rank 完整 logits 均与 c22 原件逐位一致，没有 NaN 归一化或统计量替代。

八题、两种输出长度、三阶段，共比较每项 48 个请求；B8 按 choice index 和实际请求 ID 关联，同样覆盖 48 个请求。原件封存后逐文件重新校验 SHA，最终关闭已证明恢复且撤销隔离。

源码清单：`dac257d654ad44edadddf39ec6bbc54940be4ee64676b429f3bb20d634ec2a78`。封存复核原件 SHA256：`3e31d32cdfa08aada710034057ed16ccedd8f560c94e44869453c5c38cb3146e`。

|公开名|Profile|结果|
|---|---|---|
|quant.activation_requant|text|完整 logits 逐位一致|
|lm_head.accumulation_precision|text|完整 logits 逐位一致|
|weight.scale_corruption|text|完整 logits 逐位一致|
|quant.requant_path|text|完整 logits 逐位一致|
|quant.rounding_bias|text|完整 logits 逐位一致|
|kv.misdirect.in_block|text|完整 logits 逐位一致|
|kv.misdirect.cross_block|8k|完整 logits 逐位一致|
|weight.precision|text|完整 logits 逐位一致|
|activation.precision|text|完整 logits 逐位一致|
|kv.bitflip_sign|text|完整 logits 逐位一致|
|kv.bitflip_exponent|text|完整 logits 逐位一致|
|kv.zero|text|完整 logits 逐位一致|
|kv.nan|text|完整 logits 逐位一致|
|kv.random|text|完整 logits 逐位一致|
|kv.precision|text|完整 logits 逐位一致|
|vision.operand_quant|vision|完整 logits 逐位一致|
|vision.input_quant|vision|完整 logits 逐位一致|
|quant.batch_scale_crowding|b8|完整 logits 逐位一致|
|kv.key_quant.int4.head_post|text|完整 logits 逐位一致|
|kv.key_quant.fp8_coarse.token_post|text|完整 logits 逐位一致|
|kv.key_quant.fp8_coarse.head_post|text|完整 logits 逐位一致|
|kv.key_quant.int4.token_pre|text|完整 logits 逐位一致|
|kv.key_quant.int4.head_pre|text|完整 logits 逐位一致|
|kv.key_quant.fp8_coarse.token_pre|text|完整 logits 逐位一致|
|kv.key_quant.fp8_coarse.head_pre|text|完整 logits 逐位一致|
|attention.destination_misdirect|text|完整 logits 逐位一致|
|kv.key_quant.int4.token_post|text|完整 logits 逐位一致|
|quant.saturation|text|完整 logits 逐位一致|
|comm.allreduce_quant.entry|communication|完整 logits 逐位一致|
|comm.allreduce_quant.native|communication|完整 logits 逐位一致|

这是日常等价证明；正式 L3 在同一 c23 身份上重新执行，未迁移 c22 的验收结果。
