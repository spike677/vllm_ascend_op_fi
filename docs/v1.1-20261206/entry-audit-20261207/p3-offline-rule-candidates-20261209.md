# P3 规则表与离线候选

规则表原型独立于 daily-r1；未改固定 wheel，未执行试注入。

Qwen3.8 历史对照：PASS，65 个公开名、67 个内部配方、134 条双 rank 记录。
其中 4 个 Native 配方缺历史目标声明：只证明原拒绝和缺失状态一致，不能声称这些位置已逐项证明。

实际量化候选要求同帧、同模块的 DQ 输出被 QMM 读取；旧类名仅用于历史对照，不用于新增候选准入。

| 角色 | Qwen3.8 rank 0 候选 | Qwen4 rank 0 候选 | Qwen4 代理数 |
|---|---:|---:|---:|
| decoder.mlp_output | 64 | 40 | 40 |
| decoder.generic_activation | 256 | 80 | 40 |
| decoder.input_and_post_attention_norm | 128 | 80 | 80 |
| decoder.input_and_post_attention_norm.last_four_comparison | 8 | 0 | 0 |
| decoder.swiglu_output | 64 | 40 | 40 |
| decoder.lm_head | 1 | 1 | 0 |
| decoder.logits | 1 | 1 | 0 |
| decoder.dynamic_quant_projection | 192 | 0 | 0 |
| decoder.local_column_projection | 176 | 0 | 0 |
| decoder.native_residual_projection | 176 | 0 | 0 |
| decoder.final_mlp_output_projection.last_valid_token | 1 | 0 | 0 |
| attention.output_projection | 16 | 10 | 0 |
| attention.full_attention_backend | 16 | 0 | 0 |
| attention.new_key_all_layers | 16 | 0 | 0 |
| attention.rope | 16 | 10 | 0 |
| vision.patch_conv3d | 0 | 0 | 0 |
| sampler.exponential_noise | 1 | 1 | 0 |
| tp.collective_buffers | 1 | 1 | 0 |

Qwen4 无候选：decoder.input_and_post_attention_norm.last_four_comparison、decoder.dynamic_quant_projection、decoder.local_column_projection、decoder.native_residual_projection、decoder.final_mlp_output_projection.last_valid_token、attention.full_attention_backend、attention.new_key_all_layers、vision.patch_conv3d。

Qwen4 rank 0 另有 21 个 INT8 权重模块未观测到独立 DQ/QMM 配对，保留为诊断线索。

后续按角色批量挂候选、一次有界请求、逐位置检查命中/Consumption/变化；未命中或未读的位置再交观测器诊断。KV/Native 仍需生命周期或 ABI 适配，不能套普通输出 hook。

置信度和 JSON 均不能授予通过。输入文件 SHA、各 rank 候选、缺失原因与试注入计划见同名 JSON。
