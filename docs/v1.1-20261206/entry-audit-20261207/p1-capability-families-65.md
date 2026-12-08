# 65 个公开名：能力族与模型前提

- GDN 在 Qwen3.8 已存在，C03 是既有不透明消费者契约。
- 六项 weight 写 INT8 物理权重；weight.scale_corruption 写 W8A8 的 BF16/FP32 scale；均不是 BF16 通用权重能力。
- 65名分类包含本轮不处理的3个阻塞名和第39行，不构成开发授权。
- 通用族20名是实现分类，不是Qwen4可用数；共同底座C23/C36/C37/C38仍须证明。

|公开名|capability_family|契约（含底座） / 角色|fixed_layer|模型前提|
|---|---|---|---|---|
|activation.bitflip_exponent|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R04|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|activation.bitflip_sign|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R04|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|activation.inf|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R04|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|activation.nan|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R04|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|activation.precision|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R04|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|activation.random|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R04|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|activation.swiglu_precision|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R15|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 MoE 专家的实际激活边界须可识别；融合专家不能按普通 act_fn 假设。|
|activation.zero|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R04|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|attention.alias_write_loss|kv_attention_rope|C02, C11, C23, C36, C37, C38 / R06|dispatch|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|attention.denominator_proxy|kv_attention_rope|C02, C12, C23, C36, C37, C38 / R06|dispatch|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|attention.destination_misdirect|native|C23, C26, C27, C29, C30, C36, C37, C38 / R06|native|同层同一步真实 FIA 输出 3072 列、BF16 residual 5120 列、实际有效 token 行；真实 norm 消费与 Native 恢复。3072/5120 是模型维度与故障数学前提，不是硬件限制。|
|comm.allreduce_quant.entry|tp_collective_entry|C23, C24, C36, C37, C38 / |module|真实 TP 通信入口和 N-rank 成员、实际规约张量与消费；EP 路由需另审，不能按名字推断等价。|
|comm.allreduce_quant.native|native|C23, C25, C36, C37, C38 / |native|已审 HCCL/ACL ABI、真实 TP 组、数据类型/布局和 Native collective 调用；EP 组不能代替 TP 组。|
|kv.bitflip_exponent|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.bitflip_sign|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.key_quant.fp8_coarse.head_post|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.key_quant.fp8_coarse.head_pre|kv_attention_rope|C15, C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.key_quant.fp8_coarse.token_post|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.key_quant.fp8_coarse.token_pre|kv_attention_rope|C15, C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.key_quant.int4.head_post|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.key_quant.int4.head_pre|kv_attention_rope|C15, C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.key_quant.int4.token_post|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.key_quant.int4.token_pre|kv_attention_rope|C15, C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.misdirect.cross_block|kv_attention_rope|C16, C17, C18, C19, C20, C21, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.misdirect.in_block|kv_attention_rope|C16, C17, C18, C19, C20, C21, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.nan|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.precision|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.random|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|kv.tail_corruption|native|C17, C18, C20, C23, C26, C27, C31, C36, C37, C38 / R01|native|已审注意力 KV 页面布局、真实写入与 attention 读取、Native 区域生命周期和恢复。|
|kv.zero|kv_attention_rope|C16, C17, C18, C19, C20, C23, C36, C37, C38 / R01|module|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|lm_head.accumulation_precision|generic_output|C02, C08, C23, C36, C37, C38 / R10|dispatch|真实 LM-head/logits/采样入口及消费者，词表/有效行和执行帧可对应。 MTP 是否启用是部署事实；多 token 校验/拒绝采样必须单独审查，不能仅凭 compute_logits 方法存在放行。|
|lm_head.vocabulary_collapse|generic_output|C02, C23, C33, C35, C36, C37, C38 / R10|module|非共享浮点 LM-head、实际词表分片及本 rank 目标行，零写入须有非归属证明。 MTP 是否启用是部署事实；多 token 校验/拒绝采样必须单独审查，不能仅凭 compute_logits 方法存在放行。|
|logits.inf|generic_output|C02, C09, C23, C36, C37, C38 / R08|module|真实 LM-head/logits/采样入口及消费者，词表/有效行和执行帧可对应。 MTP 是否启用是部署事实；多 token 校验/拒绝采样必须单独审查，不能仅凭 compute_logits 方法存在放行。|
|logits.nan|generic_output|C02, C09, C23, C36, C37, C38 / R08|module|真实 LM-head/logits/采样入口及消费者，词表/有效行和执行帧可对应。 MTP 是否启用是部署事实；多 token 校验/拒绝采样必须单独审查，不能仅凭 compute_logits 方法存在放行。|
|logits.random|generic_output|C02, C09, C23, C36, C37, C38 / R08|module|真实 LM-head/logits/采样入口及消费者，词表/有效行和执行帧可对应。 MTP 是否启用是部署事实；多 token 校验/拒绝采样必须单独审查，不能仅凭 compute_logits 方法存在放行。|
|matmul.accumulation_range|w8a8_quantization|C02, C04, C05, C06, C07, C23, C36, C37, C38 / R12|dispatch, module|已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。 角色为 R12 本地 ColumnParallelLinear，不与 R02 投影后缀范围混同；第39行本轮仅标注，不开发或回归。|
|mlp.contribution_loss|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R13|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 MoE 的模块返回及后续消费须现场审查；不默认将所有专家逐一注入。|
|norm.output_gain|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R07|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|norm.variance_over|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R07|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|norm.variance_under|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R07|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 现有选点依赖 input_layernorm/post_attention_layernorm；Qwen4 gated residual 需审查边界及语义。|
|projection.input_attenuation|w8a8_quantization|C04, C05, C06, C23, C36, C37, C38 / R02|module|已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。|
|projection.input_buffer_swap|native|C04, C05, C06, C23, C26, C27, C28, C36, C37, C38 / R14|dispatch, module, native|W8A8 DQ 的真实输入、同层 residual 与本地输入整行宽度相等、Native 读写租约及真实消费者。宽度属于模型/数学前提，不是硬件限制；本项不能直接套用第26行的两列宽常量。|
|projection.nonfinite|generic_module_output|C01, C02, C03, C23, C36, C37, C38 / R11|module|真实语义模块的返回结构、shape/dtype、有效行和数值消费者，保留模块层执行边界。 当前角色是最后一层 MLP down_proj，不是任意专家投影。|
|quant.activation_requant|w8a8_quantization|C04, C05, C06, C23, C36, C37, C38 / R02|dispatch, module|已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。|
|quant.batch_scale_crowding|w8a8_quantization|C04, C05, C06, C23, C36, C37, C38 / R02|dispatch, module|已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。 另需同一批次的真实多请求行映射。|
|quant.requant_path|w8a8_quantization|C02, C04, C05, C06, C07, C23, C36, C37, C38 / R02|dispatch, module|已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。|
|quant.rounding_bias|w8a8_quantization|C04, C05, C06, C23, C36, C37, C38 / R02|dispatch, module|已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。|
|quant.saturation|w8a8_quantization|C04, C05, C06, C23, C36, C37, C38 / R02|dispatch, module|已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。|
|quant.scale_overestimate|w8a8_quantization|C04, C05, C06, C23, C36, C37, C38 / R02|dispatch, module|已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。|
|quant.scale_transfer_corruption|w8a8_quantization|C04, C05, C06, C23, C36, C37, C38 / R02|dispatch, module|已审 AscendW8A8DynamicLinearMethod、INT8 DQ→QMM 配对和实际输入/scale；角色限制仍保留，W4A8 专家不能冒充 W8A8。|
|rope.position_clip|kv_attention_rope|C13, C14, C23, C36, C37, C38 / R09|dispatch|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|rope.position_row_swap|kv_attention_rope|C13, C14, C23, C36, C37, C38 / R09|dispatch|已审 attention/FIA/PA 或 fused MRoPE 的实际路径、有效行及消费者；KV 另需写入槽位、页面归属和释放前恢复。QSA cache/稀疏读取不自动复用。|
|sampling.noise_bias|generic_output|C22, C23, C36, C37, C38 / R16|dispatch|真实 LM-head/logits/采样入口及消费者，词表/有效行和执行帧可对应。 MTP 是否启用是部署事实；多 token 校验/拒绝采样必须单独审查，不能仅凭 compute_logits 方法存在放行。|
|vision.compute_precision|vision|C02, C10, C23, C36, C37, C38 / R05|dispatch|真实视觉塔 patch Conv3d、forward/forward_oot 对象、卷积参数与真实图像前向；output_gain 使用 C01，其余按各自 C10 路径核对。|
|vision.input_quant|vision|C02, C10, C23, C36, C37, C38 / R05|dispatch|真实视觉塔 patch Conv3d、forward/forward_oot 对象、卷积参数与真实图像前向；output_gain 使用 C01，其余按各自 C10 路径核对。|
|vision.operand_quant|vision|C02, C10, C23, C36, C37, C38 / R05|dispatch|真实视觉塔 patch Conv3d、forward/forward_oot 对象、卷积参数与真实图像前向；output_gain 使用 C01，其余按各自 C10 路径核对。|
|vision.output_gain|vision|C01, C02, C03, C23, C36, C37, C38 / R05|module|真实视觉塔 patch Conv3d、forward/forward_oot 对象、卷积参数与真实图像前向；output_gain 使用 C01，其余按各自 C10 路径核对。|
|vision.spatial_padding|vision|C02, C10, C23, C36, C37, C38 / R05|dispatch|真实视觉塔 patch Conv3d、forward/forward_oot 对象、卷积参数与真实图像前向；output_gain 使用 C01，其余按各自 C10 路径核对。|
|weight.bitflip_sign|int8_weight_and_w8a8_scale|C02, C23, C32, C34, C36, C37, C38 / R03|module|已审全注意力 o_proj 的 INT8 物理权重、布局、真实读取和 ACL 字节恢复；不支持 BF16 通用权重或 INT4 packed 替代。|
|weight.precision|int8_weight_and_w8a8_scale|C02, C23, C32, C34, C36, C37, C38 / R03|module|已审全注意力 o_proj 的 INT8 物理权重、布局、真实读取和 ACL 字节恢复；不支持 BF16 通用权重或 INT4 packed 替代。|
|weight.random|int8_weight_and_w8a8_scale|C02, C23, C32, C34, C36, C37, C38 / R03|module|已审全注意力 o_proj 的 INT8 物理权重、布局、真实读取和 ACL 字节恢复；不支持 BF16 通用权重或 INT4 packed 替代。|
|weight.requant_bias|int8_weight_and_w8a8_scale|C02, C23, C32, C34, C36, C37, C38 / R03|module|已审全注意力 o_proj 的 INT8 物理权重、布局、真实读取和 ACL 字节恢复；不支持 BF16 通用权重或 INT4 packed 替代。|
|weight.scale_corruption|int8_weight_and_w8a8_scale|C02, C23, C33, C35, C36, C37, C38 / R03|module|W8A8 o_proj 的 BF16 weight_scale 和 FP32 派生 scale 同步改写及恢复；不是 BF16 通用权重故障。|
|weight.sign_corruption|int8_weight_and_w8a8_scale|C02, C23, C32, C34, C36, C37, C38 / R03|module|已审全注意力 o_proj 的 INT8 物理权重、布局、真实读取和 ACL 字节恢复；不支持 BF16 通用权重或 INT4 packed 替代。|
|weight.zero|int8_weight_and_w8a8_scale|C02, C23, C32, C34, C36, C37, C38 / R03|module|已审全注意力 o_proj 的 INT8 物理权重、布局、真实读取和 ACL 字节恢复；不支持 BF16 通用权重或 INT4 packed 替代。|
