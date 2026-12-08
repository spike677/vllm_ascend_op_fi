# Qwen4 公开参考组合：65 名的模型前提预测

人工审查事实的逐项登记；不是准入规则，也不是黄区实际组合的结论。基于完整镜像源码与公开 config/量化说明；实际黄区身份待回传。

分类计数：{'REFERENCE_MODEL_PREREQUISITE_NOT_MET': 17, 'SOURCE_ROLE_CANDIDATE_ONLY': 13, 'RUNTIME_CONTRACT_REVIEW_REQUIRED': 22, 'ROLE_ADAPTATION_REQUIRED': 12, 'OUT_OF_SCOPE_NOT_ASSESSED': 1}。全部现场验证数为 0；不授予任何可开启或 L3 资格。

同一公开名可能涉及多个 fixed_layer，按层统计不能相加当作名字总数。三项历史阻塞名仅列前提，不做修复；第39行不做适配评估。

|公开名|源码前提预测|原因|
|---|---|---|
|activation.bitflip_exponent|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.bitflip_sign|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.inf|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.nan|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.precision|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.random|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|activation.swiglu_precision|ROLE_ADAPTATION_REQUIRED|专家为 fused MoE，原 act_fn 选点需要审查真实激活边界。|
|activation.zero|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|attention.alias_write_loss|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|attention.denominator_proxy|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|attention.destination_misdirect|REFERENCE_MODEL_PREREQUISITE_NOT_MET|第26行要求 FIA 3072列和 residual 5120列；参考文本 hidden_size=2048 且注意力为 QSA，不能套用该模型/数学前提。|
|comm.allreduce_quant.entry|SOURCE_ROLE_CANDIDATE_ONLY|TP入口候选存在，但实际TP/EP/PCP和规约路径、消费及恢复未证明。|
|comm.allreduce_quant.native|SOURCE_ROLE_CANDIDATE_ONLY|TP HCCL 候选可独立审查；实际组、ABI、dtype、buffer归属和恢复未证明。|
|kv.bitflip_exponent|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.bitflip_sign|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.fp8_coarse.head_post|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.fp8_coarse.head_pre|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.fp8_coarse.token_post|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.fp8_coarse.token_pre|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.int4.head_post|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.int4.head_pre|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.int4.token_post|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.key_quant.int4.token_pre|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.misdirect.cross_block|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.misdirect.in_block|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.nan|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.precision|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.random|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|kv.tail_corruption|RUNTIME_CONTRACT_REVIEW_REQUIRED|Native KV 尾部需要真实 QSA 页面布局、读写和释放证明，旧 FIA/PA 前提不能推定。|
|kv.zero|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|lm_head.accumulation_precision|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|lm_head.vocabulary_collapse|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|logits.inf|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|logits.nan|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|logits.random|SOURCE_ROLE_CANDIDATE_ONLY|源码存在可定位角色或调用候选；底座、部署选项、返回结构、有效行、数值消费者和恢复尚未现场证明。|
|matmul.accumulation_range|OUT_OF_SCOPE_NOT_ASSESSED|第39行仅保留能力分类，本轮不评估适配或实测。其 R12 是本地 ColumnParallelLinear，不能套用 R02 的投影后缀限制。|
|mlp.contribution_loss|SOURCE_ROLE_CANDIDATE_ONLY|mlp 模块存在但为 fused MoE；必须审查模块输出、后续 gated residual 消费，不能直接把 dense 结果资格移入。|
|norm.output_gain|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|norm.variance_over|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|norm.variance_under|ROLE_ADAPTATION_REQUIRED|当前角色要求 input_layernorm/post_attention_layernorm；参考实现为 attn_hyper_connection/mlp_hyper_connection，不能把名字相似的 norm 自动视作等价。|
|projection.input_attenuation|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|projection.input_buffer_swap|REFERENCE_MODEL_PREREQUISITE_NOT_MET|第20行需要 W8A8 输入与同层 input_layernorm 对应 residual 整行；参考实现改用 gated residual，原角色及宽度证明未成立。不是硬件不足。|
|projection.nonfinite|ROLE_ADAPTATION_REQUIRED|最后一层 mlp 是 MoE，不能直接取得原 dense down_proj 角色。|
|quant.activation_requant|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.batch_scale_crowding|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.requant_path|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.rounding_bias|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.saturation|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.scale_overestimate|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|quant.scale_transfer_corruption|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|rope.position_clip|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|rope.position_row_swap|RUNTIME_CONTRACT_REVIEW_REQUIRED|QSA 的缓存/稀疏读取、RoPE 与页面生命周期须新审；当前实际消费者和恢复顺序未证明。|
|sampling.noise_bias|RUNTIME_CONTRACT_REVIEW_REQUIRED|V2 采样为 fused Gumbel 路径，旧 exponential→div 消费链不可自动复用。|
|vision.compute_precision|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|vision.input_quant|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|vision.operand_quant|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|vision.output_gain|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|vision.spatial_padding|SOURCE_ROLE_CANDIDATE_ONLY|参考实现复用 Qwen3 视觉塔，仍需确认实际加载视觉塔、Conv3d/forward_oot 对象和真实图像消费；文本实例不可代替。|
|weight.bitflip_sign|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.precision|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.random|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.requant_bias|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.scale_corruption|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.sign_corruption|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
|weight.zero|REFERENCE_MODEL_PREREQUISITE_NOT_MET|参考制品中现有选点要求的 W8A8 投影或 INT8 o_proj 不成立：o_proj/GDN投影/共享专家为 FLOAT，路由专家为 W4A8；QSA q/k/v 的 W8A8 不自动进入既有角色范围。|
