# V01–V04 A2 进度

更新时间：2026-12-07T03:02:10.873478+00:00

候选源码清单：`28300c007d4e39fbae5dea76f8e2c4335b2ba60695f9fff1baca37d94152f3b4`。CPU及独立无设备安装各235项通过。下表只把已经独立审查、封存并下载校验的结果列为完成；运行中的计数另列。全部为开发证据，正式登记0。

|窗口|范围|状态|完整通过项|失败项|原件归档SHA256|
|---|---|---|---:|---|---|
|s01|Qwen只读与67配方对象对照|READONLY_SEALED_REVIEW_PASSED|双rank各67配方对象一致|无|`cb6123d29ed8a9ac0df46a1e5e1fa3f093e09287c54691d09a5623fc10a3f51f`|
|q01|Qwen第1组（12项）|V11_DEVELOPMENT_WINDOW_REVIEW_PASSED|12|无|`7ad7b60e17dd9ef9a6a2cf249029f69b22aee47672d735921bde136ce5bc0dd5`|
|q02|Qwen第2组（18项）|V11_DEVELOPMENT_WINDOW_REVIEW_PASSED|18|无|`a54404cb95451dd00672145901b7e40db89fe506907adbc854ad2d10a7107e26`|
|q03|Qwen第3组（18项）|V11_DEVELOPMENT_PARTIAL_REVIEW_FAILED_ITEM_PRESERVED|17|matmul.accumulation_range|`5bea00c2d7e71703dc5379903d93b01ef433304f51855c54eeb460cc803a3501`|
|q04|Qwen第4组（17项）|VLLM_STARTING|运行中已完成0项，未封存|—|—|
|s02|V2-Lite只读普查|POSTPONED_BY_OWNER|已准备，按新顺序暂缓|—|—|
|v01|V2-Lite第18/22/39行|POSTPONED_BY_OWNER|已准备，按新顺序暂缓|—|—|

Qwen已封存功能通过：47/65；已封存失败：1。未运行或未独立审查的项不能计入。

另行跨版本原件对照：46项基线/故障/恢复完整输出逐位一致；不同项：attention.alias_write_loss。功能回归通过不自动等于逐位对照通过。

alias的差异见 q02-alias-cross-output-note.json：16组故障输出中14组不同，基线和恢复一致；其原始empty缓冲区内容依赖分配历史是源码支持的推断，未将其标为实测根因，也未豁免逐位比较。

c22→c23的65项完整输出对照已经全部一致，64项功能通过；第39行视觉QMM路径仍被拒绝，修复待负责人决定。v1.1的相同视觉路径不得据此豁免，仍保留实际结果。无标签、无LATEST切换。

|已审查公开名|输入组|有效果请求组数|完整恢复|
|---|---|---:|---|
|lm_head.accumulation_precision|text|16|通过|
|kv.bitflip_exponent|text|16|通过|
|kv.nan|text|16|通过|
|kv.misdirect.in_block|text|16|通过|
|comm.allreduce_quant.entry|communication|16|通过|
|attention.destination_misdirect|text|16|通过|
|weight.scale_corruption|text|16|通过|
|quant.batch_scale_crowding|b8|2|通过|
|kv.key_quant.int4.token_post|text|10|通过|
|quant.saturation|text|16|通过|
|vision.operand_quant|vision|12|通过|
|kv.key_quant.fp8_coarse.token_pre|text|10|通过|
|norm.output_gain|text|16|通过|
|weight.requant_bias|text|16|通过|
|activation.swiglu_precision|text|6|通过|
|mlp.contribution_loss|text|16|通过|
|rope.position_row_swap|text|2|通过|
|weight.sign_corruption|text|16|通过|
|projection.input_attenuation|text|16|通过|
|quant.scale_overestimate|text|16|通过|
|quant.activation_requant|text|16|通过|
|lm_head.vocabulary_collapse|text|3|通过|
|attention.alias_write_loss|text|16|通过|
|projection.input_buffer_swap|text|16|通过|
|projection.nonfinite|text|16|通过|
|sampling.noise_bias|text|10|通过|
|attention.denominator_proxy|text|10|通过|
|norm.variance_over|text|16|通过|
|norm.variance_under|text|16|通过|
|quant.scale_transfer_corruption|text|16|通过|
|quant.requant_path|text|16|通过|
|quant.rounding_bias|text|16|通过|
|kv.misdirect.cross_block|8k|4|通过|
|kv.tail_corruption|text|3|通过|
|weight.bitflip_sign|text|6|通过|
|weight.zero|text|16|通过|
|weight.random|text|16|通过|
|weight.precision|text|6|通过|
|activation.bitflip_sign|text|6|通过|
|activation.bitflip_exponent|text|16|通过|
|activation.zero|text|16|通过|
|activation.nan|text|16|通过|
|activation.inf|text|16|通过|
|activation.random|text|16|通过|
|activation.precision|text|16|通过|
|kv.bitflip_sign|text|1|通过|
|kv.zero|text|14|通过|

当前顺序：q02–q04 完成并封存；M1–M6 已获“按计划实施”授权，独立分支开发；s02、v01、V04实机及V05以后暂停。见 multi-image-plan-20261207.md。

B8的一组为同批8请求；其他项的一组为一条请求。只读普查证明选点与静态适用性，不等于真实消费者或注入效果通过。
