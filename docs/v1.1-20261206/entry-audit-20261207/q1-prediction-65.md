# Q1：65 名静态预测

全部为现场证据不足，未授予开启资格。静态前提分类不等于实测不可用。
|名字|能力族|静态前提|原因|
|---|---|---|---|
|quant.batch_scale_crowding|w8a8_quantization|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.scale_overestimate|w8a8_quantization|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.activation_requant|w8a8_quantization|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|lm_head.vocabulary_collapse|generic_output|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|kv.key_quant.fp8_coarse.head_post|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.fp8_coarse.head_pre|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.fp8_coarse.token_post|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.fp8_coarse.token_pre|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.int4.head_post|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.int4.head_pre|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.int4.token_post|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.int4.token_pre|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|attention.alias_write_loss|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|vision.compute_precision|vision|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|vision.spatial_padding|vision|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|vision.output_gain|vision|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|norm.output_gain|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|lm_head.accumulation_precision|generic_output|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|weight.sign_corruption|int8_weight_and_w8a8_scale|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.requant_bias|int8_weight_and_w8a8_scale|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|projection.input_buffer_swap|native|REFERENCE_MODEL_PREREQUISITE_NOT_MET|第20行需要 W8A8 输入与同层 input_layernorm 对应 residual 整行；参考实现改用 gated residual，原角色及宽度证明未成立。不是硬件不足。|
|vision.operand_quant|vision|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|weight.scale_corruption|int8_weight_and_w8a8_scale|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|rope.position_row_swap|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|projection.nonfinite|generic_module_output|ROLE_ADAPTATION_REQUIRED|最后一层 mlp 是 MoE，不能直接取得原 dense down_proj 角色。|
|sampling.noise_bias|generic_output|RUNTIME_CONTRACT_REVIEW_REQUIRED|V2 采样为 fused Gumbel 路径，旧 exponential→div 消费链不可自动复用。|
|attention.destination_misdirect|native|REFERENCE_MODEL_PREREQUISITE_NOT_MET|第26行要求 FIA 3072列和 residual 5120列；参考文本 hidden_size=2048 且注意力为 QSA，不能套用该模型/数学前提。|
|attention.denominator_proxy|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|activation.swiglu_precision|generic_module_output|ROLE_ADAPTATION_REQUIRED|专家为 fused MoE，原 act_fn 选点需要审查真实激活边界。|
|norm.variance_over|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|norm.variance_under|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|quant.requant_path|w8a8_quantization|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.scale_transfer_corruption|w8a8_quantization|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|vision.input_quant|vision|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|quant.rounding_bias|w8a8_quantization|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|comm.allreduce_quant.entry|tp_collective_entry|SOURCE_ROLE_CANDIDATE_ONLY|TP入口候选存在，但实际TP/EP/PCP和规约路径、消费及恢复未证明。|
|comm.allreduce_quant.native|native|SOURCE_ROLE_CANDIDATE_ONLY|TP HCCL 候选可独立审查；实际组、ABI、dtype、buffer归属和恢复未证明。|
|matmul.accumulation_range|w8a8_quantization|OUT_OF_SCOPE_NOT_ASSESSED|第39行仅保留能力分类，本轮不评估适配或实测。其 R12 是本地 ColumnParallelLinear，不能套用 R02 的投影后缀限制。|
|kv.misdirect.cross_block|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.misdirect.in_block|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.tail_corruption|native|RUNTIME_CONTRACT_REVIEW_REQUIRED|Native KV 尾部需要真实 QSA 页面布局、读写和释放证明，旧 FIA/PA 前提不能推定。|
|rope.position_clip|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|mlp.contribution_loss|generic_module_output|SOURCE_ROLE_CANDIDATE_ONLY|mlp 模块存在但为 fused MoE；必须审查模块输出、后续 gated residual 消费，不能直接把 dense 结果资格移入。|
|projection.input_attenuation|w8a8_quantization|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.saturation|w8a8_quantization|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|activation.bitflip_exponent|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.bitflip_sign|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.inf|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.nan|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.precision|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.random|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.zero|generic_module_output|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|kv.bitflip_exponent|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.bitflip_sign|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.nan|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.precision|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.random|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.zero|kv_attention_rope|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|logits.inf|generic_output|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|logits.nan|generic_output|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|logits.random|generic_output|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|weight.bitflip_sign|int8_weight_and_w8a8_scale|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.precision|int8_weight_and_w8a8_scale|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.random|int8_weight_and_w8a8_scale|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.zero|int8_weight_and_w8a8_scale|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
