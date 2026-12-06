# c22 日常对照原件补采完成

30/30通过，窗口总计 60.1 分钟（含加载、检查和收尾）。8题 × 4/8 token，基线、故障、恢复三轮；B8保持八题同批，视觉使用真实图片，跨块使用超过4096 token长请求。

双rank完整logits恢复、审计归零、标准清理和隔离撤销均通过。此结果是c23比较基准，不是c23日常不变或L3登记结论。

原件清单 SHA256：`6bf19fabcdbff0cbd33787ed6ad5708672c26de02968b00e9f79dd0ab8679907`。索引 SHA256：`b541bfdfe0ca32fb48ec842f3f5e19e5be6aa2074f1a21032bb3e1c01f485fa0`。

|公开名|回答变化|非有限|inject秒|clean秒|恢复/审计|
|---|---:|---:|---:|---:|---|
|quant.activation_requant|16|0|0.326|0.334|通过|
|lm_head.accumulation_precision|16|0|0.306|0.305|通过|
|weight.scale_corruption|16|0|0.667|0.676|通过|
|quant.requant_path|16|0|0.318|0.325|通过|
|quant.rounding_bias|16|0|0.313|0.324|通过|
|kv.misdirect.in_block|0|16|0.660|0.721|通过|
|kv.misdirect.cross_block|4|0|0.641|0.724|通过|
|weight.precision|6|0|1.583|0.975|通过|
|activation.precision|16|0|0.324|0.336|通过|
|kv.bitflip_sign|1|0|0.644|0.712|通过|
|kv.bitflip_exponent|0|16|0.637|0.731|通过|
|kv.zero|14|0|0.648|0.733|通过|
|kv.nan|0|16|0.643|0.719|通过|
|kv.random|16|0|0.639|0.717|通过|
|kv.precision|7|0|0.643|0.719|通过|
|vision.operand_quant|12|0|0.304|0.303|通过|
|vision.input_quant|10|0|0.298|0.299|通过|
|quant.batch_scale_crowding|16|0|0.315|0.329|通过|
|kv.key_quant.int4.head_post|8|0|0.652|0.720|通过|
|kv.key_quant.fp8_coarse.token_post|8|0|0.648|0.714|通过|
|kv.key_quant.fp8_coarse.head_post|12|0|0.639|0.711|通过|
|kv.key_quant.int4.token_pre|6|0|0.648|0.712|通过|
|kv.key_quant.int4.head_pre|10|0|0.648|0.715|通过|
|kv.key_quant.fp8_coarse.token_pre|10|0|0.645|0.712|通过|
|kv.key_quant.fp8_coarse.head_pre|11|0|0.647|0.712|通过|
|attention.destination_misdirect|16|0|0.348|0.299|通过|
|kv.key_quant.int4.token_post|10|0|0.651|0.716|通过|
|quant.saturation|16|0|0.315|0.328|通过|
|comm.allreduce_quant.entry|16|0|0.301|0.299|通过|
|comm.allreduce_quant.native|16|0|0.301|0.299|通过|
