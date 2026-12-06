# V4 65公开项适用矩阵草稿（未经现场证实）

范围是rc1的65公开名（67内部配方）。逐项来自c22公开映射；没有新增路由/许可/登记。T5已提供结构文字证据；所有配方的注入/消费仍未现场验证。“适用”只指语义候选；“当前范围不适用”仅针对旧部署容量，不能外推整个V4。

依据与角色草稿见 [特征档案](v4-feature-profile-draft.md)，缺件R1–R6见 [只读补充清单](yellow-v4-readonly-supplement.md)。机器可读映射在 [JSON](v4-applicability-draft.json)。

|公开名|库行|静态判断|候选角色及待证项|缺件|现场状态|
|---|---|---|---|---|---|
|`weight.requant_bias`|2|需要专门适配|attention输出投影权重/scale；实际量化方法、派生副本、分片与读取路径待证；不能只改原始权重|R1/R2/R3/R5|未经现场证实|
|`weight.sign_corruption`|2|需要专门适配|attention输出投影权重/scale；实际量化方法、派生副本、分片与读取路径待证；不能只改原始权重|R1/R2/R3/R5|未经现场证实|
|`activation.swiglu_precision`|3|需要专门适配|shared/routed专家或普通激活；dense SwiGLU范围不可套专家GMM/融合激活；shared/routed、有效行/padding需分开|R1/R2/R4|未经现场证实|
|`rope.position_clip`|6|当前范围不适用|RoPE真实position；旧4096容量无法合法达到零基4096；扩容后还需RoPE适配，不是模型永久不适用|R2/R3/R5|未经现场证实|
|`projection.input_attenuation`|7|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`mlp.contribution_loss`|7|需要专门适配|shared/routed专家或普通激活；dense SwiGLU范围不可套专家GMM/融合激活；shared/routed、有效行/padding需分开|R1/R2/R4|未经现场证实|
|`quant.saturation`|9|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`quant.batch_scale_crowding`|10|当前范围不适用|真实多请求decode帧；旧max_num_seqs=1不能跨请求共享；扩大容量后仍需专家/普通量化分开审查|R2/R3/R4|未经现场证实|
|`quant.scale_overestimate`|10|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`quant.activation_requant`|11|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`lm_head.vocabulary_collapse`|12|需要专门适配|ParallelLMHead；TP8持有rank/局部词表与gather消费者、恢复区域，不能沿用TP2|R1/R2/R3|未经现场证实|
|`kv.key_quant.int4.token_post`|14|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.key_quant.int4.head_post`|14|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.key_quant.fp8_coarse.token_post`|14|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.key_quant.fp8_coarse.head_post`|14|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.key_quant.int4.token_pre`|14|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.key_quant.int4.head_pre`|14|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.key_quant.fp8_coarse.token_pre`|14|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.key_quant.fp8_coarse.head_pre`|14|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`attention.alias_write_loss`|15|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`vision.compute_precision`|16/20/32|需要专门适配|视觉patch卷积（存在性未知）；完整config和模块表未到；不据模型名断言无视觉；有塔再核forward_oot及真实消费者|R2|未经现场证实|
|`vision.spatial_padding`|17|需要专门适配|视觉patch卷积（存在性未知）；完整config和模块表未到；不据模型名断言无视觉；有塔再核forward_oot及真实消费者|R2|未经现场证实|
|`vision.output_gain`|17|需要专门适配|视觉patch卷积（存在性未知）；完整config和模块表未到；不据模型名断言无视觉；有塔再核forward_oot及真实消费者|R2|未经现场证实|
|`norm.output_gain`|18|适用（语义候选）|norm返回值；公开模型有RMSNorm；实装对象/融合分支与下游消费仍待确认，不是可直接开启|R1/R2/R4|未经现场证实|
|`lm_head.accumulation_precision`|19|需要专门适配|ParallelLMHead；TP8持有rank/局部词表与gather消费者、恢复区域，不能沿用TP2|R1/R2/R3|未经现场证实|
|`projection.input_buffer_swap`|20|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`vision.operand_quant`|20|需要专门适配|视觉patch卷积（存在性未知）；完整config和模块表未到；不据模型名断言无视觉；有塔再核forward_oot及真实消费者|R2|未经现场证实|
|`weight.scale_corruption`|21|需要专门适配|attention输出投影权重/scale；实际量化方法、派生副本、分片与读取路径待证；不能只改原始权重|R1/R2/R3/R5|未经现场证实|
|`rope.position_row_swap`|22|需要专门适配|DSA/MLA旋转输入；Qwen融合mRoPE与V4实际rotary/indexer链不同|R1/R2/R5|未经现场证实|
|`projection.nonfinite`|23|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`sampling.noise_bias`|24|适用（语义候选）|真实采样器；与模型角色关联较弱；仍须核0.30采样源码、随机输入、TP8消费者与实测效果|R1/R3|未经现场证实|
|`attention.destination_misdirect`|26|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`attention.denominator_proxy`|28|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`norm.variance_over`|30|适用（语义候选）|norm返回值；公开模型有RMSNorm；实装对象/融合分支与下游消费仍待确认，不是可直接开启|R1/R2/R4|未经现场证实|
|`norm.variance_under`|30|适用（语义候选）|norm返回值；公开模型有RMSNorm；实装对象/融合分支与下游消费仍待确认，不是可直接开启|R1/R2/R4|未经现场证实|
|`quant.scale_transfer_corruption`|31|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`quant.requant_path`|31|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`vision.input_quant`|32|需要专门适配|视觉patch卷积（存在性未知）；完整config和模块表未到；不据模型名断言无视觉；有塔再核forward_oot及真实消费者|R2|未经现场证实|
|`quant.rounding_bias`|37|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`comm.allreduce_quant.entry`|38|需要专门适配|TP collective（不是EP combine）；TP8实际组/张量/调用序号、入口或Native9.2.1身份待齐；rc1该类别只放行TP2|R1/R3/R4|未经现场证实|
|`comm.allreduce_quant.native`|38|需要专门适配|TP collective（不是EP combine）；TP8实际组/张量/调用序号、入口或Native9.2.1身份待齐；rc1该类别只放行TP2|R1/R3/R4|未经现场证实|
|`matmul.accumulation_range`|39|需要专门适配|量化投影/算子输入输出；普通W8A8与专家GMM区分；schema/形状/消费者/恢复及Native依赖待齐|R1/R2/R3/R4|未经现场证实|
|`kv.misdirect.in_block`|40|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.misdirect.cross_block`|40|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.tail_corruption`|41|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`weight.bitflip_sign`|通用|需要专门适配|attention输出投影权重/scale；实际量化方法、派生副本、分片与读取路径待证；不能只改原始权重|R1/R2/R3/R5|未经现场证实|
|`weight.zero`|通用|需要专门适配|attention输出投影权重/scale；实际量化方法、派生副本、分片与读取路径待证；不能只改原始权重|R1/R2/R3/R5|未经现场证实|
|`weight.random`|通用|需要专门适配|attention输出投影权重/scale；实际量化方法、派生副本、分片与读取路径待证；不能只改原始权重|R1/R2/R3/R5|未经现场证实|
|`weight.precision`|通用|需要专门适配|attention输出投影权重/scale；实际量化方法、派生副本、分片与读取路径待证；不能只改原始权重|R1/R2/R3/R5|未经现场证实|
|`activation.bitflip_sign`|通用|需要专门适配|shared/routed专家或普通激活；dense SwiGLU范围不可套专家GMM/融合激活；shared/routed、有效行/padding需分开|R1/R2/R4|未经现场证实|
|`activation.bitflip_exponent`|通用|需要专门适配|shared/routed专家或普通激活；dense SwiGLU范围不可套专家GMM/融合激活；shared/routed、有效行/padding需分开|R1/R2/R4|未经现场证实|
|`activation.zero`|通用|需要专门适配|shared/routed专家或普通激活；dense SwiGLU范围不可套专家GMM/融合激活；shared/routed、有效行/padding需分开|R1/R2/R4|未经现场证实|
|`activation.nan`|通用|需要专门适配|shared/routed专家或普通激活；dense SwiGLU范围不可套专家GMM/融合激活；shared/routed、有效行/padding需分开|R1/R2/R4|未经现场证实|
|`activation.inf`|通用|需要专门适配|shared/routed专家或普通激活；dense SwiGLU范围不可套专家GMM/融合激活；shared/routed、有效行/padding需分开|R1/R2/R4|未经现场证实|
|`activation.random`|通用|需要专门适配|shared/routed专家或普通激活；dense SwiGLU范围不可套专家GMM/融合激活；shared/routed、有效行/padding需分开|R1/R2/R4|未经现场证实|
|`activation.precision`|通用|需要专门适配|shared/routed专家或普通激活；dense SwiGLU范围不可套专家GMM/融合激活；shared/routed、有效行/padding需分开|R1/R2/R4|未经现场证实|
|`kv.bitflip_sign`|通用|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.bitflip_exponent`|通用|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.zero`|通用|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.nan`|通用|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.random`|通用|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`kv.precision`|通用|需要专门适配|稀疏/压缩attention与cache；latent/indexer/SWA/state布局、真实consumer及页归属缺件；Qwen写入区域不可套用|R1/R2/R3/R5|未经现场证实|
|`logits.nan`|通用|需要专门适配|logits→采样；角色候选存在；TP8词表/采样join及实装源未证，rc1词表类别不放行TP8|R1/R2/R3|未经现场证实|
|`logits.inf`|通用|需要专门适配|logits→采样；角色候选存在；TP8词表/采样join及实装源未证，rc1词表类别不放行TP8|R1/R2/R3|未经现场证实|
|`logits.random`|通用|需要专门适配|logits→采样；角色候选存在；TP8词表/采样join及实装源未证，rc1词表类别不放行TP8|R1/R2/R3|未经现场证实|

## 不在65公开名内的历史V4任务

|任务|当前结论|缺件|
|---|---|---|
|第13行router噪声|需要专门适配；T7确认旧F6为no-op无效，须补真实拒绝负例；CPU契约已补，未经现场证实|R1/R2/R3/R4/R6|
|公共8 MoE combine|需要专门适配；旧D1 observed=0，不能用CPU原型代替真实行join，未经现场证实|R3/R4|
|V4历史第7行init_routing|需要专门适配；未实测；不同于上表两个rc1第7行代理，未经现场证实|R1/R3/R4|
|库行8 CP padding|角色存在性未证；DP1不等于CP关闭，不能与公共8或新配置故障任务混并，未经现场证实|R2/R3/R4|

T0–T7更新详见特征档案首节与public030/stack-entry-review.md。量化方案等待T10；MC2内部shape未观测，48行旧说法已撤回，padding=null；不因47文件SHA匹配授予V4资格。
