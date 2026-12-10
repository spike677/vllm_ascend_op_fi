# Qwen4：65 个名字只读缺口表

适配分类于 2026-12-10 修订；运行时数字仍来自 12-09 qwen4-w01 原件：7 项 unavailable、58 项 unknown、0 项可开启，不代表此后新候选实测。该原件中 C23/C36/C37/C38 均未证明。

“改代码”仅指需要补语义角色/契约/绑定，不授权现在修改。位置索引来自原件，嵌套作用域关系不等于消费证明。

## 按 fixed_layer 统计

| fixed_layer | 分类计数（同名可跨层） |
|---|---|
| dispatch | 改代码 10, 不可用 2, 未走到 4, RoPE 入口适配 2, attention 后端适配 1 |
| module | 改代码 27, KV 后端适配 14, 未走到 1, 不可用 10 |
| native | 不可用 4 |

## 逐项

| 名字 | 机制族 | fixed_layer | 运行时 | 后续工作 | 原因 |
|---|---|---|---|---|---|
| quant.batch_scale_crowding | w8a8_quantization | dispatch,module | unavailable | 改代码 | 20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。 本轮 max-num-seqs=1，多请求同批行归属未走到。 |
| quant.scale_overestimate | w8a8_quantization | dispatch,module | unknown | 改代码 | 20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。 |
| quant.activation_requant | w8a8_quantization | dispatch,module | unknown | 改代码 | 20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。 |
| lm_head.vocabulary_collapse | generic_output | module | unknown | 改代码 | 复用输出端原语；补 V2 logits→sampling 行关联与实际词表分片。temperature=0 未验证随机采样分支。 |
| kv.key_quant.fp8_coarse.head_post | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.key_quant.fp8_coarse.head_pre | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.key_quant.fp8_coarse.token_post | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.key_quant.fp8_coarse.token_pre | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.key_quant.int4.head_post | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.key_quant.int4.head_pre | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.key_quant.int4.token_post | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.key_quant.int4.token_pre | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| attention.alias_write_loss | kv_attention_rope | dispatch | unknown | 不可用 | 保留历史阻塞；本次只读证据不解除阻塞。 |
| vision.compute_precision | vision | dispatch | unavailable | 未走到 | 本窗口 language-model-only，没有视觉 Conv3d；不能据此断言整个模型不支持视觉。 |
| vision.spatial_padding | vision | dispatch | unavailable | 未走到 | 本窗口 language-model-only，没有视觉 Conv3d；不能据此断言整个模型不支持视觉。 |
| vision.output_gain | vision | module | unavailable | 未走到 | 本窗口 language-model-only，没有视觉 Conv3d；不能据此断言整个模型不支持视觉。 |
| norm.output_gain | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| lm_head.accumulation_precision | generic_output | dispatch | unknown | 改代码 | 复用输出端原语；补 V2 logits→sampling 行关联与实际词表分片。temperature=0 未验证随机采样分支。 |
| weight.sign_corruption | int8_weight_and_w8a8_scale | module | unknown | 不可用 | 当前角色要求的 attention o_proj 为非量化路径；40 个 W4A8 专家不能当作 INT8 o_proj。换角色或 packed 权重支持须另批。 |
| weight.requant_bias | int8_weight_and_w8a8_scale | module | unknown | 不可用 | 当前角色要求的 attention o_proj 为非量化路径；40 个 W4A8 专家不能当作 INT8 o_proj。换角色或 packed 权重支持须另批。 |
| projection.input_buffer_swap | native | dispatch,module,native | unknown | 不可用 | 本轮不适配 Native。Qwen4 hidden_size=2048，与原 residual 5120 布局不同；实际 QSA/GDN 也不能替代已审 FIA/Native 路径。 |
| vision.operand_quant | vision | dispatch | unavailable | 未走到 | 本窗口 language-model-only，没有视觉 Conv3d；不能据此断言整个模型不支持视觉。 |
| weight.scale_corruption | int8_weight_and_w8a8_scale | module | unknown | 不可用 | 当前角色要求的 attention o_proj 为非量化路径；40 个 W4A8 专家不能当作 INT8 o_proj。换角色或 packed 权重支持须另批。 |
| rope.position_row_swap | kv_attention_rope | dispatch | unknown | RoPE 入口适配 | 框架已有位置与旋转计算；注入工具需定位 QSA 的实际 RoPE 入口，核对有效 token 行、position 与 cos/sin 的关系、融合分支和真实消费；不是 KV 缓存写入适配。 |
| projection.nonfinite | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| sampling.noise_bias | generic_output | dispatch | unknown | 改代码 | 复用输出端原语；补 V2 logits→sampling 行关联与实际词表分片。temperature=0 未验证随机采样分支。 |
| attention.destination_misdirect | native | native | unavailable | 不可用 | 本轮不适配 Native。Qwen4 hidden_size=2048，与原 residual 5120 布局不同；实际 QSA/GDN 也不能替代已审 FIA/Native 路径。 |
| attention.denominator_proxy | kv_attention_rope | dispatch | unknown | attention 后端适配 | 第 28 行 denominator 现象代理；需定位 QSA 实际 attention 结果、时点和消费，不能沿用 FIA 入口或冒充内部 denominator 机理注入。 |
| activation.swiglu_precision | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| norm.variance_over | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| norm.variance_under | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| quant.requant_path | w8a8_quantization | dispatch,module | unknown | 改代码 | 20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。 |
| quant.scale_transfer_corruption | w8a8_quantization | dispatch,module | unknown | 改代码 | 20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。 |
| vision.input_quant | vision | dispatch | unavailable | 未走到 | 本窗口 language-model-only，没有视觉 Conv3d；不能据此断言整个模型不支持视觉。 |
| quant.rounding_bias | w8a8_quantization | dispatch,module | unknown | 改代码 | 20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。 |
| comm.allreduce_quant.entry | tp_collective_entry | module | unknown | 改代码 | 已见 vllm::all_reduce，TP 实际成员 [0,1]；并行组源码漂移仍待语义审查，不能仅凭组存在放行。 |
| comm.allreduce_quant.native | native | native | unknown | 不可用 | 本轮不适配 Native。Qwen4 hidden_size=2048，与原 residual 5120 布局不同；实际 QSA/GDN 也不能替代已审 FIA/Native 路径。 |
| matmul.accumulation_range | w8a8_quantization | dispatch,module | unknown | 改代码 | 20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。 |
| kv.misdirect.cross_block | kv_attention_rope | module | unknown | 不可用 | 保留历史阻塞；本次只读证据不解除阻塞。 |
| kv.misdirect.in_block | kv_attention_rope | module | unknown | 不可用 | 保留历史阻塞；本次只读证据不解除阻塞。 |
| kv.tail_corruption | native | native | unknown | 不可用 | 本轮不适配 Native。Qwen4 hidden_size=2048，与原 residual 5120 布局不同；实际 QSA/GDN 也不能替代已审 FIA/Native 路径。 |
| rope.position_clip | kv_attention_rope | dispatch | unknown | RoPE 入口适配 | 框架已有位置与旋转计算；注入工具需定位 QSA 的实际 RoPE 入口，核对有效 token 行、position 与 cos/sin 的关系、融合分支和真实消费；不是 KV 缓存写入适配。 |
| mlp.contribution_loss | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| projection.input_attenuation | w8a8_quantization | module | unknown | 改代码 | 20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。 |
| quant.saturation | w8a8_quantization | dispatch,module | unknown | 改代码 | 20 个 W8A8 模块可见，但 QSA shared_dynamic_quant 内部 DQ→QMM 消费尚无完整观测；PreparedLinearInput 和角色需单独审查。 |
| activation.bitflip_exponent | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| activation.bitflip_sign | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| activation.inf | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| activation.nan | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| activation.precision | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| activation.random | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| activation.zero | generic_module_output | module | unknown | 改代码 | 复用数值原语；新增角色与 V2 绑定。gated residual 的 mix/combine 不是原 RMSNorm forward；MoE 内部 SwiGLU 浮点结果尚未观测。 |
| kv.bitflip_exponent | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.bitflip_sign | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.nan | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.precision | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.random | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| kv.zero | kv_attention_rope | module | unknown | KV 后端适配 | 框架已有 QSA raw/compressed/index cache 读写；注入工具需适配 owner、布局、写入时点、真实消费及释放围栏。GDN 递推状态不是分页 K/V。现有模块边界不能证明内部缓存恢复。 |
| logits.inf | generic_output | module | unknown | 改代码 | 复用输出端原语；补 V2 logits→sampling 行关联与实际词表分片。temperature=0 未验证随机采样分支。 |
| logits.nan | generic_output | module | unknown | 改代码 | 复用输出端原语；补 V2 logits→sampling 行关联与实际词表分片。temperature=0 未验证随机采样分支。 |
| logits.random | generic_output | module | unknown | 改代码 | 复用输出端原语；补 V2 logits→sampling 行关联与实际词表分片。temperature=0 未验证随机采样分支。 |
| weight.bitflip_sign | int8_weight_and_w8a8_scale | module | unknown | 不可用 | 当前角色要求的 attention o_proj 为非量化路径；40 个 W4A8 专家不能当作 INT8 o_proj。换角色或 packed 权重支持须另批。 |
| weight.precision | int8_weight_and_w8a8_scale | module | unknown | 不可用 | 当前角色要求的 attention o_proj 为非量化路径；40 个 W4A8 专家不能当作 INT8 o_proj。换角色或 packed 权重支持须另批。 |
| weight.random | int8_weight_and_w8a8_scale | module | unknown | 不可用 | 当前角色要求的 attention o_proj 为非量化路径；40 个 W4A8 专家不能当作 INT8 o_proj。换角色或 packed 权重支持须另批。 |
| weight.zero | int8_weight_and_w8a8_scale | module | unknown | 不可用 | 当前角色要求的 attention o_proj 为非量化路径；40 个 W4A8 专家不能当作 INT8 o_proj。换角色或 packed 权重支持须另批。 |
